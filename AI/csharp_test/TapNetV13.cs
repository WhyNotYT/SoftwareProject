// TapNet v13 inference: input LayerNorm -> stacked BiGRU (residual) -> attn(+mean+max) pooling
// -> MLP -> LayerNorm -> head, float32, SIMD dot products.  No UnityEngine types so the parity
// harness compiles it too.
//
// Mirrors AI/tapnet_v13/export.py:forward.
//
// File (little-endian, per array an int32 count then float32 payload):
//   cfg[22] = {13, Fs, W, DELAY_MS, COOL_MS, MODEL_THR, NCLS, PEAK_RUN, PEAK_FLOOR,
//              H_GRU, N_LAYERS, POOL(1=multi), H_MLP, N_MLP, H_HEAD, ATTN,
//              PRE_MS, POST_MS, GRID_N, USE_RAW, BIDIR, ACCEPT_FROM, IN_LN}
//   scale_d[6], scale_r[6], in_ln_w[12], in_ln_b[12],
//   per layer i: gru{i}_wih_f, gru{i}_whh_f, gru{i}_bih_f, gru{i}_bhh_f,
//                gru{i}_wih_b, gru{i}_whh_b, gru{i}_bih_b, gru{i}_bhh_b,
//   attn_w[A x 2H], attn_b[A], attn_v[A], attn_bv[1],
//   mlp_w{i}, mlp_b{i} (N_MLP each), ln_w[HM], ln_b[HM],
//   head_w1[HH x HM], head_b1[HH], head_w2[NCLS x HH], head_b2[NCLS]
//
// Forward:
//   R: (GRID_N) x 6 raw, oldest first (accel g, gyro rad/s); W = GRID_N - 1
//   d[t] = R[t+1]-R[t]   r[t] = R[t+1]-mean(R[1..W])   x = concat(d/scale_d, r/scale_r)
//   x = LayerNorm(x) per timestep (if IN_LN)
//   per GRU layer: out = BiGRU(x); x = (layer 0) ? out : x + out
//   pooled = POOL ? concat(attn-pool, mean, max) : attn-pool        (2H or 6H)
//   MLP layers -> LayerNorm -> head -> softmax

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;

sealed class TapNetV13
{
    public const int FormatVersion = 13;

    public readonly int Fs, W, NCls, GridN, HG, NLayers, Pool, HM, NMLP, HH, Attn, AcceptFrom, InLn;
    public readonly float DelayMs, CoolMs, Thr, PeakRun, PeakFloor;
    public const int C = 12;

    sealed class GruLayer
    {
        public float[] wihF, whhF, bihF, bhhF, wihB, whhB, bihB, bhhB;
    }

    readonly float[] scaleD, scaleR, inLnW, inLnB;
    readonly GruLayer[] layers;
    readonly float[] attnW, attnB, attnV, attnBV;
    readonly float[][] mlpW, mlpB;
    readonly float[] lnW, lnB, headW1, headB1, headW2, headB2;

    readonly float[] mean, x, hIn, hidden, alpha, ctx, pooled, z, tmp, probs, logits, headTmp;
    readonly float[] gi, gh, hState;

    public TapNetV13(byte[] data)
    {
        var arrays = new List<float[]>();
        using (var r = new BinaryReader(new MemoryStream(data)))
        {
            while (r.BaseStream.Position < r.BaseStream.Length)
            {
                int n = r.ReadInt32();
                if (n < 0 || n > 40000000) throw new Exception("bad array size " + n);
                var raw = r.ReadBytes(n * 4);
                if (raw.Length != n * 4) throw new Exception("file truncated");
                var a = new float[n];
                Buffer.BlockCopy(raw, 0, a, 0, raw.Length);
                arrays.Add(a);
            }
        }
        var cfg = arrays[0];
        if (cfg.Length < 22 || (int)cfg[0] != FormatVersion)
            throw new Exception("not a v13 model (cfg[0]=" + (cfg.Length > 0 ? cfg[0] : -1) + ")");
        Fs = (int)cfg[1]; W = (int)cfg[2]; DelayMs = cfg[3]; CoolMs = cfg[4]; Thr = cfg[5];
        NCls = (int)cfg[6]; PeakRun = cfg[7]; PeakFloor = cfg[8];
        HG = (int)cfg[9]; NLayers = (int)cfg[10]; Pool = (int)cfg[11];
        HM = (int)cfg[12]; NMLP = (int)cfg[13]; HH = (int)cfg[14]; Attn = (int)cfg[15];
        GridN = (int)cfg[18]; AcceptFrom = (int)cfg[20]; InLn = (int)cfg[21];
        if (Fs <= 0 || W <= 0 || NCls <= 0 || NLayers <= 0 || NMLP <= 0 || GridN != W + 1)
            throw new Exception("bad cfg");

        int idx = 1, DG = 2 * HG;
        scaleD = Take(arrays, ref idx); scaleR = Take(arrays, ref idx);
        inLnW = Take(arrays, ref idx); inLnB = Take(arrays, ref idx);
        layers = new GruLayer[NLayers];
        for (int i = 0; i < NLayers; i++)
        {
            int input = i == 0 ? C : DG;
            layers[i] = new GruLayer
            {
                wihF = Take(arrays, ref idx), whhF = Take(arrays, ref idx),
                bihF = Take(arrays, ref idx), bhhF = Take(arrays, ref idx),
                wihB = Take(arrays, ref idx), whhB = Take(arrays, ref idx),
                bihB = Take(arrays, ref idx), bhhB = Take(arrays, ref idx),
            };
            Check(layers[i].wihF.Length == 3 * HG * input, "wih_f" + i);
            Check(layers[i].whhF.Length == 3 * HG * HG, "whh_f" + i);
            Check(layers[i].wihB.Length == 3 * HG * input, "wih_b" + i);
            Check(layers[i].whhB.Length == 3 * HG * HG, "whh_b" + i);
        }
        attnW = Take(arrays, ref idx); attnB = Take(arrays, ref idx);
        attnV = Take(arrays, ref idx); attnBV = Take(arrays, ref idx);
        mlpW = new float[NMLP][]; mlpB = new float[NMLP][];
        for (int i = 0; i < NMLP; i++) mlpW[i] = Take(arrays, ref idx);
        for (int i = 0; i < NMLP; i++) mlpB[i] = Take(arrays, ref idx);
        lnW = Take(arrays, ref idx); lnB = Take(arrays, ref idx);
        headW1 = Take(arrays, ref idx); headB1 = Take(arrays, ref idx);
        headW2 = Take(arrays, ref idx); headB2 = Take(arrays, ref idx);

        int pooledDim = DG * (Pool == 1 ? 3 : 1);
        Check(scaleD.Length == 6 && scaleR.Length == 6, "scales");
        Check(inLnW.Length == C && inLnB.Length == C, "in_ln");
        Check(attnW.Length == Attn * DG, "attn_w"); Check(attnB.Length == Attn, "attn_b");
        Check(attnV.Length == Attn, "attn_v"); Check(attnBV.Length == 1, "attn_bv");
        for (int i = 0; i < NMLP; i++)
        {
            int input = i == 0 ? pooledDim : HM;
            Check(mlpW[i].Length == HM * input, "mlp_w" + i);
            Check(mlpB[i].Length == HM, "mlp_b" + i);
        }
        Check(lnW.Length == HM && lnB.Length == HM, "layernorm");
        Check(headW1.Length == HH * HM, "head_w1"); Check(headB1.Length == HH, "head_b1");
        Check(headW2.Length == NCls * HH, "head_w2"); Check(headB2.Length == NCls, "head_b2");

        mean = new float[6]; x = new float[W * C]; hIn = new float[W * DG]; hidden = new float[W * DG];
        alpha = new float[W]; ctx = new float[DG]; pooled = new float[pooledDim];
        z = new float[HM]; tmp = new float[HM];
        probs = new float[NCls]; logits = new float[NCls]; headTmp = new float[HH];
        gi = new float[3 * HG]; gh = new float[3 * HG]; hState = new float[HG];
    }

    static float[] Take(List<float[]> a, ref int i)
    {
        if (i >= a.Count) throw new Exception("model file ended early (array " + i + ")");
        return a[i++];
    }

    static void Check(bool ok, string what)
    {
        if (!ok) throw new Exception("model size mismatch: " + what);
    }

    static float Sigmoid(float v) { return 1f / (1f + MathF.Exp(-v)); }

    static float Gelu(float v)
    {
        return 0.5f * v * (1f + MathF.Tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }

    // SIMD dot product: sum_i w[row + i] * v[vOff + i]
    static float Dot(float[] w, int row, float[] v, int vOff, int inDim)
    {
        int width = Vector<float>.Count;
        var acc = Vector<float>.Zero;
        int i = 0;
        for (; i <= inDim - width; i += width)
            acc += new Vector<float>(w, row + i) * new Vector<float>(v, vOff + i);
        float s = 0f;
        for (int k = 0; k < width; k++) s += acc[k];
        for (; i < inDim; i++) s += w[row + i] * v[vOff + i];
        return s;
    }

    public float[] Forward(float[] R)
    {
        ForwardLogits(R);
        float max = float.MinValue;
        for (int i = 0; i < NCls; i++) if (logits[i] > max) max = logits[i];
        float sum = 0f;
        for (int i = 0; i < NCls; i++) { probs[i] = MathF.Exp(logits[i] - max); sum += probs[i]; }
        for (int i = 0; i < NCls; i++) probs[i] /= sum;
        return probs;
    }

    public float[] ForwardLogits(float[] R)
    {
        if (R.Length != GridN * 6)
            throw new Exception("window must have " + (GridN * 6) + " floats, got " + R.Length);
        int DG = 2 * HG;
        // ---- preprocessing
        for (int c = 0; c < 6; c++)
        {
            float s = 0f;
            for (int t = 1; t <= W; t++) s += R[t * 6 + c];
            mean[c] = s / W;
        }
        for (int t = 0; t < W; t++)
        {
            int row = (t + 1) * 6, xo = t * C;
            for (int c = 0; c < 6; c++)
            {
                x[xo + c] = (R[row + c] - R[row - 6 + c]) / scaleD[c];
                x[xo + 6 + c] = (R[row + c] - mean[c]) / scaleR[c];
            }
        }
        // ---- input LayerNorm over the 12 channels per timestep
        if (InLn == 1)
        {
            for (int t = 0; t < W; t++)
            {
                int xo = t * C;
                float mu = 0f;
                for (int c = 0; c < C; c++) mu += x[xo + c];
                mu /= C;
                float var = 0f;
                for (int c = 0; c < C; c++) { float q = x[xo + c] - mu; var += q * q; }
                var /= C;
                float inv = 1f / MathF.Sqrt(var + 1e-5f);
                for (int c = 0; c < C; c++) x[xo + c] = (x[xo + c] - mu) * inv * inLnW[c] + inLnB[c];
            }
        }

        // ---- stacked BiGRU with residual between layers
        for (int layer = 0; layer < NLayers; layer++)
        {
            var g = layers[layer];
            float[] inputBuf = layer == 0 ? x : hIn;
            int input = layer == 0 ? C : DG;
            int stride = input;
            Array.Clear(hState, 0, HG);
            for (int t = 0; t < W; t++)
                GruStep(inputBuf, t * stride, input, hState, g.wihF, g.whhF, g.bihF, g.bhhF, hidden, t * DG);
            Array.Clear(hState, 0, HG);
            for (int t = W - 1; t >= 0; t--)
                GruStep(inputBuf, t * stride, input, hState, g.wihB, g.whhB, g.bihB, g.bhhB, hidden, t * DG + HG);
            if (layer > 0)
                for (int i = 0; i < W * DG; i++) hIn[i] += hidden[i];   // residual
            else
                Array.Copy(hidden, hIn, W * DG);
        }
        Array.Copy(hIn, hidden, W * DG);    // hIn now holds the last layer's output

        // ---- pooling
        float maxE = float.MinValue;
        for (int t = 0; t < W; t++)
        {
            float e = attnBV[0];
            for (int k = 0; k < Attn; k++)
            {
                float s = attnB[k] + Dot(attnW, k * DG, hidden, t * DG, DG);
                e += attnV[k] * MathF.Tanh(s);
            }
            alpha[t] = e;
            if (e > maxE) maxE = e;
        }
        float sumE = 0f;
        for (int t = 0; t < W; t++) { alpha[t] = MathF.Exp(alpha[t] - maxE); sumE += alpha[t]; }
        for (int i = 0; i < DG; i++) ctx[i] = 0f;
        for (int t = 0; t < W; t++)
        {
            float a = alpha[t] / sumE;
            for (int i = 0; i < DG; i++) ctx[i] += a * hidden[t * DG + i];
        }
        if (Pool == 1)
        {
            Array.Copy(ctx, pooled, DG);
            for (int i = 0; i < DG; i++)
            {
                float m = 0f, mx = float.MinValue;
                for (int t = 0; t < W; t++)
                {
                    float v = hidden[t * DG + i];
                    m += v;
                    if (v > mx) mx = v;
                }
                pooled[DG + i] = m / W;
                pooled[2 * DG + i] = mx;
            }
        }
        else
        {
            Array.Copy(ctx, pooled, DG);
        }

        // ---- MLP layers
        float[] cur = pooled;
        for (int layer = 0; layer < NMLP; layer++)
        {
            int input = layer == 0 ? pooled.Length : HM;
            for (int o = 0; o < HM; o++)
            {
                tmp[o] = Gelu(mlpB[layer][o] + Dot(mlpW[layer], o * input, cur, 0, input));
            }
            Array.Copy(tmp, z, HM);
            cur = z;
        }
        float[] mlpOut = z;

        // ---- LayerNorm
        float mu2 = 0f;
        for (int i = 0; i < HM; i++) mu2 += mlpOut[i];
        mu2 /= HM;
        float variance = 0f;
        for (int i = 0; i < HM; i++) { float q = mlpOut[i] - mu2; variance += q * q; }
        variance /= HM;
        float inv2 = 1f / MathF.Sqrt(variance + 1e-5f);
        for (int i = 0; i < HM; i++) mlpOut[i] = (mlpOut[i] - mu2) * inv2 * lnW[i] + lnB[i];

        // ---- head
        for (int o = 0; o < HH; o++)
            headTmp[o] = Gelu(headB1[o] + Dot(headW1, o * HM, mlpOut, 0, HM));
        for (int o = 0; o < NCls; o++)
            logits[o] = headB2[o] + Dot(headW2, o * HH, headTmp, 0, HH);
        return logits;
    }

    void GruStep(float[] xIn, int xo, int input, float[] h, float[] wih, float[] whh,
                 float[] bih, float[] bhh, float[] outH, int outOff)
    {
        int H = HG;
        for (int o = 0; o < 3 * H; o++)
        {
            gi[o] = bih[o] + Dot(wih, o * input, xIn, xo, input);
            gh[o] = bhh[o] + Dot(whh, o * H, h, 0, H);
        }
        for (int o = 0; o < H; o++)
        {
            float r = Sigmoid(gi[o] + gh[o]);
            float zz = Sigmoid(gi[H + o] + gh[H + o]);
            float n = MathF.Tanh(gi[2 * H + o] + r * gh[2 * H + o]);
            float next = (1f - zz) * n + zz * h[o];
            h[o] = next;
            outH[outOff + o] = next;
        }
    }
}
