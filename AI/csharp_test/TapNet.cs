// TapNet v9 inference: peak-gated BiGRU + MLP hybrid, float32.
//
// This file is the Unity-ready model implementation (no UnityEngine types) and is
// also compiled by the standalone parity test in this folder.
//
// Model file: little-endian, for each array an int32 element count then float32 values.
//   cfg[18] = {9, Fs, W, DELAY_MS, COOL_MS, MODEL_THR, nClasses, PEAK_RUN, PEAK_FLOOR,
//              USE_RAW, BIDIR, POOL, H_GRU, H_MLP, H_HEAD, ATTN, USE_GRU, USE_MLP}
//   scale_d[6], scale_r[6],
//   [Wih_f[3H x 12], Whh_f[3H x H], bih_f[3H], bhh_f[3H],  (+ reverse if BIDIR)]
//   [attn_w[A x DG], attn_b[A], attn_v[A], attn_bv[1]],
//   [mlp_w1[HM x (W/POOL*12)], mlp_b1[HM], mlp_w2[HM x HM], mlp_b2[HM]],
//   ln_w[DG+DM], ln_b[DG+DM], head_w1[HH x (DG+DM)], head_b1[HH], head_w2[nClasses x HH], head_b2[nClasses]
//
// Forward (must match tapnet_v9/export.py):
//   R: (W+1) x 6 raw samples, oldest first (accel g, gyro rad/s)
//   d[t] = R[t+1]-R[t]                  r[t] = R[t+1]-mean(R[1..W])
//   x = concat(d/scale_d, r/scale_r)    -> 12 channels
//   BiGRU over t -> attention pooling over both directions
//   MLP over average-pooled x (channel-major flatten of the pooled (C, W/POOL) map)
//   LayerNorm(concat(gru, mlp)) -> GELU -> Linear -> logits -> softmax

using System;
using System.Collections.Generic;
using System.IO;

sealed class TapNet
{
    public const int FormatVersion = 9;
    public const float DelayMinMs = 20f, DelayMaxMs = 100f;

    public readonly int Fs, W, NCls, C, Pool, HG, HM, HH, Attn, DG, DM;
    public readonly bool UseRaw, Bidir, UseGru, UseMlp;
    public readonly float DelayMs, CoolMs, Thr, PeakRun, PeakFloor;

    readonly float[] scaleD, scaleR;
    readonly float[] wihF, whhF, bihF, bhhF, wihB, whhB, bihB, bhhB;
    readonly float[] attnW, attnB, attnV, attnBV;
    readonly float[] mlpW1, mlpB1, mlpW2, mlpB2;
    readonly float[] lnW, lnB, headW1, headB1, headW2, headB2;

    readonly float[] mean, x, hOut, alpha, ctx, pooled, m1, m2, z, probs, logits;
    readonly float[] gi, gh, hh, headTmp;

    public TapNet(byte[] data)
    {
        var arrays = new List<float[]>();
        using (var r = new BinaryReader(new MemoryStream(data)))
        {
            while (r.BaseStream.Position < r.BaseStream.Length)
            {
                int n = r.ReadInt32();
                if (n < 0 || n > 20000000) throw new Exception("bad array size " + n);
                var raw = r.ReadBytes(n * 4);
                if (raw.Length != n * 4) throw new Exception("file truncated");
                var a = new float[n];
                Buffer.BlockCopy(raw, 0, a, 0, raw.Length);
                arrays.Add(a);
            }
        }
        if (arrays.Count < 20) throw new Exception("expected a v9 hybrid model, got " + arrays.Count + " arrays");
        var cfg = arrays[0];
        if (cfg.Length < 18 || (int)cfg[0] != FormatVersion) throw new Exception("not a v9 model (cfg[0]=" + (cfg.Length > 0 ? cfg[0] : -1) + ")");
        Fs = (int)cfg[1]; W = (int)cfg[2]; DelayMs = cfg[3]; CoolMs = cfg[4]; Thr = cfg[5]; NCls = (int)cfg[6];
        PeakRun = cfg[7]; PeakFloor = cfg[8];
        UseRaw = cfg[9] != 0; Bidir = cfg[10] != 0; Pool = (int)cfg[11];
        HG = (int)cfg[12]; HM = (int)cfg[13]; HH = (int)cfg[14]; Attn = (int)cfg[15];
        UseGru = cfg[16] != 0; UseMlp = cfg[17] != 0;
        if (Fs <= 0 || W <= 0 || NCls <= 0 || Pool <= 0 || W % Pool != 0) throw new Exception("bad cfg (W/Pool)");
        if (!UseGru && !UseMlp) throw new Exception("model has neither branch");
        C = UseRaw ? 12 : 6;
        DG = UseGru ? HG * (Bidir ? 2 : 1) : 0;
        DM = UseMlp ? HM : 0;

        int idx = 1;
        scaleD = Take(arrays, ref idx); scaleR = Take(arrays, ref idx);
        if (UseGru)
        {
            wihF = Take(arrays, ref idx); whhF = Take(arrays, ref idx); bihF = Take(arrays, ref idx); bhhF = Take(arrays, ref idx);
            if (Bidir) { wihB = Take(arrays, ref idx); whhB = Take(arrays, ref idx); bihB = Take(arrays, ref idx); bhhB = Take(arrays, ref idx); }
            attnW = Take(arrays, ref idx); attnB = Take(arrays, ref idx); attnV = Take(arrays, ref idx); attnBV = Take(arrays, ref idx);
        }
        if (UseMlp)
        {
            mlpW1 = Take(arrays, ref idx); mlpB1 = Take(arrays, ref idx); mlpW2 = Take(arrays, ref idx); mlpB2 = Take(arrays, ref idx);
        }
        lnW = Take(arrays, ref idx); lnB = Take(arrays, ref idx);
        headW1 = Take(arrays, ref idx); headB1 = Take(arrays, ref idx); headW2 = Take(arrays, ref idx); headB2 = Take(arrays, ref idx);

        int D = DG + DM, pIn = W / Pool * C;
        Check(scaleD.Length == 6, "scale_d"); Check(scaleR.Length == 6, "scale_r");
        if (UseGru)
        {
            Check(wihF.Length == 3 * HG * C, "Wih_f"); Check(whhF.Length == 3 * HG * HG, "Whh_f");
            Check(bihF.Length == 3 * HG && bhhF.Length == 3 * HG, "b_f");
            if (Bidir)
            {
                Check(wihB.Length == 3 * HG * C, "Wih_b"); Check(whhB.Length == 3 * HG * HG, "Whh_b");
                Check(bihB.Length == 3 * HG && bhhB.Length == 3 * HG, "b_b");
            }
            Check(attnW.Length == Attn * DG, "attn_w"); Check(attnB.Length == Attn, "attn_b");
            Check(attnV.Length == Attn, "attn_v"); Check(attnBV.Length == 1, "attn_bv");
        }
        if (UseMlp)
        {
            Check(mlpW1.Length == HM * pIn, "mlp_w1"); Check(mlpB1.Length == HM, "mlp_b1");
            Check(mlpW2.Length == HM * HM, "mlp_w2"); Check(mlpB2.Length == HM, "mlp_b2");
        }
        Check(lnW.Length == D && lnB.Length == D, "layernorm");
        Check(headW1.Length == HH * D, "head_w1"); Check(headB1.Length == HH, "head_b1");
        Check(headW2.Length == NCls * HH, "head_w2"); Check(headB2.Length == NCls, "head_b2");

        mean = new float[6]; x = new float[W * C];
        hOut = new float[W * DG]; alpha = new float[W]; ctx = new float[DG];
        pooled = new float[pIn]; m1 = new float[HM]; m2 = new float[HM];
        z = new float[D]; probs = new float[NCls]; logits = new float[NCls];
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
        // matches torch.nn.GELU(approximate="tanh")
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
        if (R.Length != (W + 1) * 6) throw new Exception("window must have " + ((W + 1) * 6) + " floats, got " + R.Length);
        // ---- preprocessing: first difference + window-demeaned raw, per-channel scale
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
                if (UseRaw) x[xo + 6 + c] = (R[row + c] - mean[c]) / scaleR[c];
            }
        }

        // ---- GRU branch (bidirectional; outputs aligned to t)
        if (UseGru)
        {
            Array.Clear(hh, 0, HG);
            for (int t = 0; t < W; t++)
                GruStep(x, t * C, hh, wihF, whhF, bihF, bhhF, hOut, t * DG);
            if (Bidir)
            {
                Array.Clear(hh, 0, HG);
                for (int t = W - 1; t >= 0; t--)
                    GruStep(x, t * C, hh, wihB, whhB, bihB, bhhB, hOut, t * DG + HG);
            }
            // attention pooling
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
            float sum = 0f;
            for (int t = 0; t < W; t++) { alpha[t] = MathF.Exp(alpha[t] - maxE); sum += alpha[t]; }
            for (int i = 0; i < DG; i++) ctx[i] = 0f;
            for (int t = 0; t < W; t++)
            {
                float a = alpha[t];
                for (int i = 0; i < DG; i++) ctx[i] += a * hOut[t * DG + i];
            }
            for (int i = 0; i < DG; i++) ctx[i] /= sum;
        }

        // ---- MLP branch: average pool x (C, W/Pool), channels-major flatten (like torch avg_pool1d)
        if (UseMlp)
        {
            int wp = W / Pool;
            for (int c = 0; c < C; c++)
                for (int t = 0; t < wp; t++)
                {
                    float s = 0f;
                    for (int p = 0; p < Pool; p++) s += x[(t * Pool + p) * C + c];
                    pooled[c * wp + t] = s / Pool;
                }
            int pIn = pooled.Length;
            for (int o = 0; o < HM; o++)
            {
                float s = mlpB1[o];
                int row = o * pIn;
                for (int i = 0; i < pIn; i++) s += mlpW1[row + i] * pooled[i];
                m1[o] = Gelu(s);
            }
            for (int o = 0; o < HM; o++)
            {
                float s = mlpB2[o];
                int row = o * HM;
                for (int i = 0; i < HM; i++) s += mlpW2[row + i] * m1[i];
                m2[o] = Gelu(s);
            }
        }

        // ---- fusion + LayerNorm + head
        int d = DG + DM;
        for (int i = 0; i < DG; i++) z[i] = ctx[i];
        for (int i = 0; i < DM; i++) z[DG + i] = m2[i];
        float mu = 0f;
        for (int i = 0; i < d; i++) mu += z[i];
        mu /= d;
        float var = 0f;
        for (int i = 0; i < d; i++) { float q = z[i] - mu; var += q * q; }
        var /= d;
        float inv = 1f / MathF.Sqrt(var + 1e-5f);
        for (int i = 0; i < d; i++) z[i] = (z[i] - mu) * inv * lnW[i] + lnB[i];
        for (int o = 0; o < HH; o++)
        {
            float s = headB1[o];
            int row = o * d;
            for (int i = 0; i < d; i++) s += headW1[row + i] * z[i];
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
        int H = HG;
        for (int o = 0; o < 3 * H; o++)
        {
            float a = bih[o], b = bhh[o];
            int ri = o * C, rh = o * H;
            for (int i = 0; i < C; i++) a += wih[ri + i] * xIn[xo + i];
            for (int i = 0; i < H; i++) b += whh[rh + i] * h[i];
            gi[o] = a; gh[o] = b;
        }
        for (int o = 0; o < H; o++)
        {
            float r = Sigmoid(gi[o] + gh[o]);
            float zz = Sigmoid(gi[H + o] + gh[H + o]);
            float n = MathF.Tanh(gi[2 * H + o] + r * gh[2 * H + o]);
            float v = (1f - zz) * n + zz * h[o];
            h[o] = v;
            outH[outOff + o] = v;
        }
    }
}
