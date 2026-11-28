// TapNet v13 inference: input LayerNorm -> stacked BiGRU (residual) -> attention(+mean+max)
// pooling -> MLP -> LayerNorm -> head, float32 with SIMD dot products.
//
// Mirrors AI/tapnet_v13/export.py:forward.
//
// File layout (little-endian; each array is an int32 count followed by float32 payload):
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
// Forward input R is (GRID_N x 6), oldest first: accel in g, gyro in rad/s.
using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;

/// <summary>Minimal, allocation-free TapNet v13 float32 inference.</summary>
internal sealed class TapNet
{
    public const int FormatVersion = 13;
    public const int Channels = 12;

    public readonly int Fs, W, NCls, GridN, HG, NLayers, Pool, HM, NMLP, HH, Attn, AcceptFrom, InLn;
    public readonly float DelayMs, CoolMs, Thr, PeakRun, PeakFloor;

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

    public TapNet(byte[] data)
    {
        var arrays = new List<float[]>();
        using (var reader = new BinaryReader(new MemoryStream(data)))
        {
            while (reader.BaseStream.Position < reader.BaseStream.Length)
            {
                int count = reader.ReadInt32();
                if (count < 0 || count > 40000000) throw new Exception("bad array size " + count);
                var raw = reader.ReadBytes(count * 4);
                if (raw.Length != count * 4) throw new Exception("file truncated");
                var array = new float[count];
                Buffer.BlockCopy(raw, 0, array, 0, raw.Length);
                arrays.Add(array);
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

        int index = 1, dg = 2 * HG;
        scaleD = Take(arrays, ref index); scaleR = Take(arrays, ref index);
        inLnW = Take(arrays, ref index); inLnB = Take(arrays, ref index);
        layers = new GruLayer[NLayers];
        for (int i = 0; i < NLayers; i++)
        {
            int input = i == 0 ? Channels : dg;
            layers[i] = new GruLayer
            {
                wihF = Take(arrays, ref index), whhF = Take(arrays, ref index),
                bihF = Take(arrays, ref index), bhhF = Take(arrays, ref index),
                wihB = Take(arrays, ref index), whhB = Take(arrays, ref index),
                bihB = Take(arrays, ref index), bhhB = Take(arrays, ref index),
            };
            Check(layers[i].wihF.Length == 3 * HG * input, "wih_f" + i);
            Check(layers[i].whhF.Length == 3 * HG * HG, "whh_f" + i);
            Check(layers[i].wihB.Length == 3 * HG * input, "wih_b" + i);
            Check(layers[i].whhB.Length == 3 * HG * HG, "whh_b" + i);
        }
        attnW = Take(arrays, ref index); attnB = Take(arrays, ref index);
        attnV = Take(arrays, ref index); attnBV = Take(arrays, ref index);
        mlpW = new float[NMLP][]; mlpB = new float[NMLP][];
        for (int i = 0; i < NMLP; i++) mlpW[i] = Take(arrays, ref index);
        for (int i = 0; i < NMLP; i++) mlpB[i] = Take(arrays, ref index);
        lnW = Take(arrays, ref index); lnB = Take(arrays, ref index);
        headW1 = Take(arrays, ref index); headB1 = Take(arrays, ref index);
        headW2 = Take(arrays, ref index); headB2 = Take(arrays, ref index);

        int pooledDim = dg * (Pool == 1 ? 3 : 1);
        Check(scaleD.Length == 6 && scaleR.Length == 6, "scales");
        Check(inLnW.Length == Channels && inLnB.Length == Channels, "in_ln");
        Check(attnW.Length == Attn * dg, "attn_w"); Check(attnB.Length == Attn, "attn_b");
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

        mean = new float[6]; x = new float[W * Channels]; hIn = new float[W * dg]; hidden = new float[W * dg];
        alpha = new float[W]; ctx = new float[dg]; pooled = new float[pooledDim];
        z = new float[HM]; tmp = new float[HM];
        probs = new float[NCls]; logits = new float[NCls]; headTmp = new float[HH];
        gi = new float[3 * HG]; gh = new float[3 * HG]; hState = new float[HG];
    }

    static float[] Take(List<float[]> arrays, ref int index)
    {
        if (index >= arrays.Count) throw new Exception("model file ended early (array " + index + ")");
        return arrays[index++];
    }

    static void Check(bool ok, string what)
    {
        if (!ok) throw new Exception("model size mismatch: " + what);
    }

    static float Sigmoid(float value) => 1f / (1f + MathF.Exp(-value));

    static float Gelu(float value)
    {
        return 0.5f * value * (1f + MathF.Tanh(0.7978845608028654f * (value + 0.044715f * value * value * value)));
    }

    // SIMD dot product: sum_i w[row + i] * v[vOff + i].
    static float Dot(float[] w, int row, float[] v, int vOff, int inDim)
    {
        int width = Vector<float>.Count;
        var acc = Vector<float>.Zero;
        int i = 0;
        for (; i <= inDim - width; i += width)
            acc += new Vector<float>(w, row + i) * new Vector<float>(v, vOff + i);
        float sum = 0f;
        for (int k = 0; k < width; k++) sum += acc[k];
        for (; i < inDim; i++) sum += w[row + i] * v[vOff + i];
        return sum;
    }

    /// <summary>Runs the network and returns the (reused) softmax probability array.</summary>
    public float[] Forward(float[] r)
    {
        ForwardLogits(r);
        float max = float.MinValue;
        for (int i = 0; i < NCls; i++) if (logits[i] > max) max = logits[i];
        float sum = 0f;
        for (int i = 0; i < NCls; i++) { probs[i] = MathF.Exp(logits[i] - max); sum += probs[i]; }
        for (int i = 0; i < NCls; i++) probs[i] /= sum;
        return probs;
    }

    public float[] ForwardLogits(float[] r)
    {
        if (r.Length != GridN * 6)
            throw new Exception("window must have " + (GridN * 6) + " floats, got " + r.Length);

        int dg = 2 * HG;

        // ---- preprocessing
        for (int c = 0; c < 6; c++)
        {
            float sum = 0f;
            for (int t = 1; t <= W; t++) sum += r[t * 6 + c];
            mean[c] = sum / W;
        }
        for (int t = 0; t < W; t++)
        {
            int row = (t + 1) * 6, xo = t * Channels;
            for (int c = 0; c < 6; c++)
            {
                x[xo + c] = (r[row + c] - r[row - 6 + c]) / scaleD[c];
                x[xo + 6 + c] = (r[row + c] - mean[c]) / scaleR[c];
            }
        }

        // ---- input LayerNorm over the 12 channels per timestep
        if (InLn == 1)
        {
            for (int t = 0; t < W; t++)
            {
                int xo = t * Channels;
                float mu = 0f;
                for (int c = 0; c < Channels; c++) mu += x[xo + c];
                mu /= Channels;
                float variance = 0f;
                for (int c = 0; c < Channels; c++) { float q = x[xo + c] - mu; variance += q * q; }
                variance /= Channels;
                float inv = 1f / MathF.Sqrt(variance + 1e-5f);
                for (int c = 0; c < Channels; c++) x[xo + c] = (x[xo + c] - mu) * inv * inLnW[c] + inLnB[c];
            }
        }

        // ---- stacked BiGRU with residual between layers
        for (int layer = 0; layer < NLayers; layer++)
        {
            var g = layers[layer];
            float[] inputBuf = layer == 0 ? x : hIn;
            int input = layer == 0 ? Channels : dg;
            int stride = input;

            Array.Clear(hState, 0, HG);
            for (int t = 0; t < W; t++)
                GruStep(inputBuf, t * stride, input, hState, g.wihF, g.whhF, g.bihF, g.bhhF, hidden, t * dg);

            Array.Clear(hState, 0, HG);
            for (int t = W - 1; t >= 0; t--)
                GruStep(inputBuf, t * stride, input, hState, g.wihB, g.whhB, g.bihB, g.bhhB, hidden, t * dg + HG);

            if (layer > 0)
            {
                for (int i = 0; i < W * dg; i++) hIn[i] += hidden[i];   // residual
            }
            else
            {
                Array.Copy(hidden, hIn, W * dg);
            }
        }
        Array.Copy(hIn, hidden, W * dg);    // hIn holds the last layer's output

        // ---- pooling: attention + mean + max
        float maxE = float.MinValue;
        for (int t = 0; t < W; t++)
        {
            float e = attnBV[0];
            for (int k = 0; k < Attn; k++)
            {
                float s = attnB[k] + Dot(attnW, k * dg, hidden, t * dg, dg);
                e += attnV[k] * MathF.Tanh(s);
            }
            alpha[t] = e;
            if (e > maxE) maxE = e;
        }
        float sumE = 0f;
        for (int t = 0; t < W; t++) { alpha[t] = MathF.Exp(alpha[t] - maxE); sumE += alpha[t]; }

        for (int i = 0; i < dg; i++) ctx[i] = 0f;
        for (int t = 0; t < W; t++)
        {
            float a = alpha[t] / sumE;
            for (int i = 0; i < dg; i++) ctx[i] += a * hidden[t * dg + i];
        }

        if (Pool == 1)
        {
            Array.Copy(ctx, pooled, dg);
            for (int i = 0; i < dg; i++)
            {
                float sum = 0f, max = float.MinValue;
                for (int t = 0; t < W; t++)
                {
                    float value = hidden[t * dg + i];
                    sum += value;
                    if (value > max) max = value;
                }
                pooled[dg + i] = sum / W;
                pooled[2 * dg + i] = max;
            }
        }
        else
        {
            Array.Copy(ctx, pooled, dg);
        }

        // ---- MLP layers
        float[] current = pooled;
        for (int layer = 0; layer < NMLP; layer++)
        {
            int input = layer == 0 ? pooled.Length : HM;
            for (int o = 0; o < HM; o++)
                tmp[o] = Gelu(mlpB[layer][o] + Dot(mlpW[layer], o * input, current, 0, input));
            Array.Copy(tmp, z, HM);
            current = z;
        }

        // ---- LayerNorm
        float mu2 = 0f;
        for (int i = 0; i < HM; i++) mu2 += z[i];
        mu2 /= HM;
        float variance2 = 0f;
        for (int i = 0; i < HM; i++) { float q = z[i] - mu2; variance2 += q * q; }
        variance2 /= HM;
        float inv2 = 1f / MathF.Sqrt(variance2 + 1e-5f);
        for (int i = 0; i < HM; i++) z[i] = (z[i] - mu2) * inv2 * lnW[i] + lnB[i];

        // ---- head
        for (int o = 0; o < HH; o++)
            headTmp[o] = Gelu(headB1[o] + Dot(headW1, o * HM, z, 0, HM));
        for (int o = 0; o < NCls; o++)
            logits[o] = headB2[o] + Dot(headW2, o * HH, headTmp, 0, HH);
        return logits;
    }

    void GruStep(float[] xIn, int xo, int input, float[] h, float[] wih, float[] whh,
                 float[] bih, float[] bhh, float[] outH, int outOff)
    {
        int hSize = HG;
        for (int o = 0; o < 3 * hSize; o++)
        {
            gi[o] = bih[o] + Dot(wih, o * input, xIn, xo, input);
            gh[o] = bhh[o] + Dot(whh, o * hSize, h, 0, hSize);
        }
        for (int o = 0; o < hSize; o++)
        {
            float reset = Sigmoid(gi[o] + gh[o]);
            float update = Sigmoid(gi[hSize + o] + gh[hSize + o]);
            float candidate = MathF.Tanh(gi[2 * hSize + o] + reset * gh[2 * hSize + o]);
            float next = (1f - update) * candidate + update * h[o];
            h[o] = next;
            outH[outOff + o] = next;
        }
    }
}
