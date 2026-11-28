// TapNet v12 inference: IMU-only BiGRU(attention) -> MLP -> head, float32.
//
// Mirrors AI/tapnet_v12/export.py:forward.  No UnityEngine types, so the parity harness in this
// folder compiles it too.
//
// Model file (little-endian, per array an int32 count then float32 values):
//   cfg[20] = {12, Fs, W, DELAY_MS, COOL_MS, MODEL_THR, NCLS, PEAK_RUN, PEAK_FLOOR,
//              H_GRU, H_MLP, N_MLP, H_HEAD, ATTN, PRE_MS, POST_MS, GRID_N, USE_RAW, BIDIR,
//              ACCEPT_FROM}
//   scale_d[6], scale_r[6],
//   gru_wih_f[3H x 12], gru_whh_f[3H x H], gru_bih_f[3H], gru_bhh_f[3H],
//   gru_wih_b, gru_whh_b, gru_bih_b, gru_bhh_b,
//   attn_w[A x 2H], attn_b[A], attn_v[A], attn_bv[1],
//   mlp_w0[HM x 2H], .. mlp_w{N-1}, mlp_b0[HM], .. mlp_b{N-1},
//   ln_w[HM], ln_b[HM], head_w1[HH x HM], head_b1[HH], head_w2[NCLS x HH], head_b2[NCLS]
//
// Forward:
//   R: (GRID_N) x 6 raw samples, oldest first (accel g, gyro rad/s); W = GRID_N - 1
//   d[t] = R[t+1]-R[t]        r[t] = R[t+1]-mean(R[1..W])
//   x = concat(d/scale_d, r/scale_r)            (W, 12)
//   BiGRU -> attention pooling -> 2H
//   N MLP layers: GELU(Linear) each
//   LayerNorm -> Linear(HH) -> GELU -> Linear(NCLS) -> softmax
//
// Classes: none, left, right, up, down, front; a tap is accepted only when arg-max >= ACCEPT_FROM.

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;

sealed class TapNetV12
{
    public const int FormatVersion = 12;

    public readonly int Fs, W, NCls, GridN, HG, HM, NMLP, HH, Attn, AcceptFrom;
    public readonly float DelayMs, CoolMs, Thr, PeakRun, PeakFloor;
    public const int C = 12;

    readonly float[] scaleD, scaleR;
    readonly float[] wihF, whhF, bihF, bhhF, wihB, whhB, bihB, bhhB;
    readonly float[] attnW, attnB, attnV, attnBV;
    readonly float[][] mlpW, mlpB;
    readonly float[] lnW, lnB, headW1, headB1, headW2, headB2;

    readonly float[] mean, x, hOut, alpha, ctx, z, tmp, probs, logits;
    readonly float[] gi, gh, hh, headTmp;

    public TapNetV12(byte[] data)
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
        if (arrays.Count < 23)
            throw new Exception("expected a v12 model (>=23 arrays), got " + arrays.Count);
        var cfg = arrays[0];
        if (cfg.Length < 20 || (int)cfg[0] != FormatVersion)
            throw new Exception("not a v12 model (cfg[0]=" + (cfg.Length > 0 ? cfg[0] : -1) + ")");
        Fs = (int)cfg[1]; W = (int)cfg[2]; DelayMs = cfg[3]; CoolMs = cfg[4]; Thr = cfg[5];
        NCls = (int)cfg[6]; PeakRun = cfg[7]; PeakFloor = cfg[8];
        HG = (int)cfg[9]; HM = (int)cfg[10]; NMLP = (int)cfg[11]; HH = (int)cfg[12];
        Attn = (int)cfg[13]; GridN = (int)cfg[16]; AcceptFrom = (int)cfg[19];
        if (Fs <= 0 || W <= 0 || NCls <= 0 || NMLP <= 0 || GridN != W + 1)
            throw new Exception("bad cfg (W/GRID_N/NMLP)");

        int idx = 1, DG = 2 * HG;
        scaleD = Take(arrays, ref idx); scaleR = Take(arrays, ref idx);
        wihF = Take(arrays, ref idx); whhF = Take(arrays, ref idx);
        bihF = Take(arrays, ref idx); bhhF = Take(arrays, ref idx);
        wihB = Take(arrays, ref idx); whhB = Take(arrays, ref idx);
        bihB = Take(arrays, ref idx); bhhB = Take(arrays, ref idx);
        attnW = Take(arrays, ref idx); attnB = Take(arrays, ref idx);
        attnV = Take(arrays, ref idx); attnBV = Take(arrays, ref idx);
        mlpW = new float[NMLP][]; mlpB = new float[NMLP][];
        for (int i = 0; i < NMLP; i++) mlpW[i] = Take(arrays, ref idx);
        for (int i = 0; i < NMLP; i++) mlpB[i] = Take(arrays, ref idx);
        lnW = Take(arrays, ref idx); lnB = Take(arrays, ref idx);
        headW1 = Take(arrays, ref idx); headB1 = Take(arrays, ref idx);
        headW2 = Take(arrays, ref idx); headB2 = Take(arrays, ref idx);

        Check(scaleD.Length == 6 && scaleR.Length == 6, "scales");
        Check(wihF.Length == 3 * HG * C, "Wih_f"); Check(whhF.Length == 3 * HG * HG, "Whh_f");
        Check(bihF.Length == 3 * HG && bhhF.Length == 3 * HG, "b_f");
        Check(wihB.Length == 3 * HG * C, "Wih_b"); Check(whhB.Length == 3 * HG * HG, "Whh_b");
        Check(bihB.Length == 3 * HG && bhhB.Length == 3 * HG, "b_b");
        Check(attnW.Length == Attn * DG, "attn_w"); Check(attnB.Length == Attn, "attn_b");
        Check(attnV.Length == Attn, "attn_v"); Check(attnBV.Length == 1, "attn_bv");
        for (int i = 0; i < NMLP; i++)
        {
            int input = i == 0 ? DG : HM;
            Check(mlpW[i].Length == HM * input, "mlp_w" + i);
            Check(mlpB[i].Length == HM, "mlp_b" + i);
        }
        Check(lnW.Length == HM && lnB.Length == HM, "layernorm");
        Check(headW1.Length == HH * HM, "head_w1"); Check(headB1.Length == HH, "head_b1");
        Check(headW2.Length == NCls * HH, "head_w2"); Check(headB2.Length == NCls, "head_b2");

        mean = new float[6]; x = new float[W * C];
        hOut = new float[W * DG]; alpha = new float[W]; ctx = new float[DG];
        z = new float[HM]; tmp = new float[HM];
        probs = new float[NCls]; logits = new float[NCls];
        gi = new float[3 * HG]; gh = new float[3 * HG]; hh = new float[HG]; headTmp = new float[HH];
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

        int DG = 2 * HG;
        Array.Clear(hh, 0, HG);
        for (int t = 0; t < W; t++) GruStep(x, t * C, hh, wihF, whhF, bihF, bhhF, hOut, t * DG);
        Array.Clear(hh, 0, HG);
        for (int t = W - 1; t >= 0; t--) GruStep(x, t * C, hh, wihB, whhB, bihB, bhhB, hOut, t * DG + HG);

        // ---- attention pooling
        float maxE = float.MinValue;
        for (int t = 0; t < W; t++)
        {
            float e = attnBV[0];
            for (int k = 0; k < Attn; k++)
            {
                float s = attnB[k];
                int row = k * DG;
                for (int i = 0; i < DG; i++) s += attnW[row + i] * hOut[t * DG + i];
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
            float a = alpha[t];
            for (int i = 0; i < DG; i++) ctx[i] += a * hOut[t * DG + i];
        }
        for (int i = 0; i < DG; i++) ctx[i] /= sumE;

        // ---- MLP layers after the GRU (input DG, then HM each)
        float[] cur = ctx;
        for (int layer = 0; layer < NMLP; layer++)
        {
            int input = layer == 0 ? DG : HM;
            float[] w = mlpW[layer], b = mlpB[layer];
            for (int o = 0; o < HM; o++)
            {
                float s = b[o];
                int row = o * input;
                for (int i = 0; i < input; i++) s += w[row + i] * cur[i];
                tmp[o] = Gelu(s);
            }
            Array.Copy(tmp, z, HM);
            cur = z;
        }
        float[] pooled = z;

        // ---- LayerNorm
        float mu = 0f;
        for (int i = 0; i < HM; i++) mu += pooled[i];
        mu /= HM;
        float var = 0f;
        for (int i = 0; i < HM; i++) { float q = pooled[i] - mu; var += q * q; }
        var /= HM;
        float inv = 1f / MathF.Sqrt(var + 1e-5f);
        for (int i = 0; i < HM; i++) pooled[i] = (pooled[i] - mu) * inv * lnW[i] + lnB[i];

        // ---- head
        for (int o = 0; o < HH; o++)
        {
            float s = headB1[o];
            int row = o * HM;
            for (int i = 0; i < HM; i++) s += headW1[row + i] * pooled[i];
            headTmp[o] = Gelu(s);
        }
        for (int o = 0; o < NCls; o++)
        {
            float s = headB2[o];
            int row = o * HH;
            for (int i = 0; i < HH; i++) s += headW2[row + i] * headTmp[i];
            logits[o] = s;
        }
        return logits;
    }

    void GruStep(float[] xIn, int xo, float[] h, float[] wih, float[] whh, float[] bih, float[] bhh,
                 float[] outH, int outOff)
    {
        int H = HG, v = Vector<float>.Count;
        for (int o = 0; o < 3 * H; o++)
        {
            int ri = o * C, rh = o * H;
            var accX = Vector<float>.Zero;
            int i = 0;
            for (; i <= C - v; i += v) accX += new Vector<float>(wih, ri + i) * new Vector<float>(xIn, xo + i);
            float a = bih[o];
            for (int k = 0; k < v; k++) a += accX[k];
            for (; i < C; i++) a += wih[ri + i] * xIn[xo + i];

            var accH = Vector<float>.Zero;
            int j = 0;
            for (; j <= H - v; j += v) accH += new Vector<float>(whh, rh + j) * new Vector<float>(h, j);
            float b = bhh[o];
            for (int k = 0; k < v; k++) b += accH[k];
            for (; j < H; j++) b += whh[rh + j] * h[j];
            gi[o] = a; gh[o] = b;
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
