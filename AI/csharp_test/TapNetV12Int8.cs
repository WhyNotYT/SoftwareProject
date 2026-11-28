// TapNet v12 INT8 runner: the GRU recurrence is int8 (W_hh int8 x h int8 -> int32), while the input
// projection, attention, MLP, LayerNorm and head stay float32.
//
// Mirrors AI/tapnet_v12/quantize.py:forward_int8 exactly, so the parity harness compares them.
//
// File (little-endian, per array an int32 count then the payload):
//   cfg[20] (f32), s_h[1] (f32), scale_d[6], scale_r[6],
//   gru_wih_f (f32), gru_whh_f_q (int8), gru_whh_f_s (f32), gru_bih_f, gru_bhh_f,
//   gru_wih_b, gru_whh_b_q (int8), gru_whh_b_s, gru_bih_b, gru_bhh_b,
//   attn_w, attn_b, attn_v, attn_bv,
//   mlp_w0, mlp_b0, ln_w, ln_b, head_w1, head_b1, head_w2, head_b2
//
//   W_hh_q is (3H x H) int8 with one scale per output row; h is quantised as round(h / s_h).

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;

sealed class TapNetV12Int8
{
    public const int FormatVersion = 14;

    public readonly int Fs, W, NCls, GridN, HG, HM, HH, Attn, AcceptFrom;
    public readonly float DelayMs, CoolMs, Thr, PeakRun, PeakFloor, SH;
    public const int C = 12;

    readonly float[] scaleD, scaleR;
    readonly float[] wihF, whhFS, bihF, bhhF;
    readonly float[] wihB, whhBS, bihB, bhhB;
    readonly short[] whhFQ, whhBQ;
    readonly float[] attnW, attnB, attnV, attnBV;
    readonly float[] mlpW0, mlpB0, lnW, lnB, headW1, headB1, headW2, headB2;

    readonly float[] mean, x, hidden, alpha, ctx, z, probs, logits, headTmp;
    readonly float[] gi, gh, hState;
    readonly short[] hq;
    readonly int[] acc;

    // order + payload type of the arrays in the file
    static readonly string[] Order = {
        "cfg", "s_h", "scale_d", "scale_r",
        "gru_wih_f", "gru_whh_f_q", "gru_whh_f_s", "gru_bih_f", "gru_bhh_f",
        "gru_wih_b", "gru_whh_b_q", "gru_whh_b_s", "gru_bih_b", "gru_bhh_b",
        "attn_w", "attn_b", "attn_v", "attn_bv",
        "mlp_w0", "mlp_b0", "ln_w", "ln_b", "head_w1", "head_b1", "head_w2", "head_b2",
    };
    static readonly bool[] IsInt8 = {
        false, false, false, false,
        false, true, false, false, false,
        false, true, false, false, false,
        false, false, false, false,
        false, false, false, false, false, false, false, false,
    };

    public TapNetV12Int8(byte[] data)
    {
        var floats = new Dictionary<string, float[]>();
        var ints = new Dictionary<string, sbyte[]>();
        using (var reader = new BinaryReader(new MemoryStream(data)))
        {
            for (int index = 0; index < Order.Length; index++)
            {
                if (reader.BaseStream.Position >= reader.BaseStream.Length)
                    throw new Exception("model file ended early at " + Order[index]);
                int n = reader.ReadInt32();
                if (n < 0 || n > 40000000) throw new Exception("bad array size " + n);
                if (IsInt8[index])
                {
                    var raw = reader.ReadBytes(n);
                    if (raw.Length != n) throw new Exception("file truncated");
                    ints[Order[index]] = Array.ConvertAll(raw, b => (sbyte)b);
                }
                else
                {
                    var raw = reader.ReadBytes(n * 4);
                    if (raw.Length != n * 4) throw new Exception("file truncated");
                    var a = new float[n];
                    Buffer.BlockCopy(raw, 0, a, 0, raw.Length);
                    floats[Order[index]] = a;
                }
            }
        }

        var cfg = floats["cfg"];
        if (cfg.Length < 20 || (int)cfg[0] != FormatVersion)
            throw new Exception("not a v12 int8 model (cfg[0]=" + (cfg.Length > 0 ? cfg[0] : -1) + ")");
        Fs = (int)cfg[1]; W = (int)cfg[2]; DelayMs = cfg[3]; CoolMs = cfg[4]; Thr = cfg[5];
        NCls = (int)cfg[6]; PeakRun = cfg[7]; PeakFloor = cfg[8];
        HG = (int)cfg[9]; HM = (int)cfg[10]; HH = (int)cfg[12]; Attn = (int)cfg[13];
        GridN = (int)cfg[16]; AcceptFrom = (int)cfg[19];
        SH = floats["s_h"][0];
        if (Fs <= 0 || W <= 0 || NCls <= 0 || GridN != W + 1 || SH <= 0)
            throw new Exception("bad cfg (W/GRID_N/s_h)");

        scaleD = floats["scale_d"]; scaleR = floats["scale_r"];
        wihF = floats["gru_wih_f"]; whhFQ = Widen(ints["gru_whh_f_q"]); whhFS = floats["gru_whh_f_s"];
        bihF = floats["gru_bih_f"]; bhhF = floats["gru_bhh_f"];
        wihB = floats["gru_wih_b"]; whhBQ = Widen(ints["gru_whh_b_q"]); whhBS = floats["gru_whh_b_s"];
        bihB = floats["gru_bih_b"]; bhhB = floats["gru_bhh_b"];
        attnW = floats["attn_w"]; attnB = floats["attn_b"]; attnV = floats["attn_v"];
        attnBV = floats["attn_bv"];
        mlpW0 = floats["mlp_w0"]; mlpB0 = floats["mlp_b0"];
        lnW = floats["ln_w"]; lnB = floats["ln_b"];
        headW1 = floats["head_w1"]; headB1 = floats["head_b1"];
        headW2 = floats["head_w2"]; headB2 = floats["head_b2"];

        Check(scaleD.Length == 6 && scaleR.Length == 6, "scales");
        Check(wihF.Length == 3 * HG * C, "Wih_f"); Check(whhFQ.Length == 3 * HG * HG, "Whh_f_q");
        Check(whhFS.Length == 3 * HG, "Whh_f_s");
        Check(bihF.Length == 3 * HG && bhhF.Length == 3 * HG, "b_f");
        Check(wihB.Length == 3 * HG * C, "Wih_b"); Check(whhBQ.Length == 3 * HG * HG, "Whh_b_q");
        Check(whhBS.Length == 3 * HG, "Whh_b_s");
        Check(bihB.Length == 3 * HG && bhhB.Length == 3 * HG, "b_b");
        Check(attnW.Length == Attn * 2 * HG, "attn_w"); Check(attnB.Length == Attn, "attn_b");
        Check(attnV.Length == Attn, "attn_v"); Check(attnBV.Length == 1, "attn_bv");
        Check(mlpW0.Length == HM * 2 * HG, "mlp_w0"); Check(mlpB0.Length == HM, "mlp_b0");
        Check(lnW.Length == HM && lnB.Length == HM, "layernorm");
        Check(headW1.Length == HH * HM, "head_w1"); Check(headB1.Length == HH, "head_b1");
        Check(headW2.Length == NCls * HH, "head_w2"); Check(headB2.Length == NCls, "head_b2");

        mean = new float[6]; x = new float[W * C];
        hidden = new float[W * 2 * HG]; alpha = new float[W]; ctx = new float[2 * HG];
        z = new float[HM]; probs = new float[NCls]; logits = new float[NCls];
        headTmp = new float[HH];
        gi = new float[3 * HG]; gh = new float[3 * HG];
        hState = new float[HG]; hq = new short[HG]; acc = new int[3 * HG];
    }

    static short[] Widen(sbyte[] source)
    {
        var result = new short[source.Length];
        for (int i = 0; i < source.Length; i++) result[i] = source[i];
        return result;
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
        int DG = 2 * HG;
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

        // ---- BiGRU: input projection float32, recurrence int8
        Array.Clear(hState, 0, HG);
        Array.Clear(hq, 0, HG);
        for (int t = 0; t < W; t++)
            GruStep(x, t * C, wihF, whhFQ, whhFS, bihF, bhhF, hidden, t * DG);
        Array.Clear(hState, 0, HG);
        Array.Clear(hq, 0, HG);
        for (int t = W - 1; t >= 0; t--)
            GruStep(x, t * C, wihB, whhBQ, whhBS, bihB, bhhB, hidden, t * DG + HG);

        // ---- attention (float)
        float maxE = float.MinValue;
        for (int t = 0; t < W; t++)
        {
            float e = attnBV[0];
            for (int k = 0; k < Attn; k++)
            {
                float s = attnB[k];
                int row = k * DG;
                for (int i = 0; i < DG; i++) s += attnW[row + i] * hidden[t * DG + i];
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
            for (int i = 0; i < DG; i++) ctx[i] += a * hidden[t * DG + i];
        }
        for (int i = 0; i < DG; i++) ctx[i] /= sumE;

        // ---- MLP + LayerNorm + head (float)
        for (int o = 0; o < HM; o++)
        {
            float s = mlpB0[o];
            int row = o * DG;
            for (int i = 0; i < DG; i++) s += mlpW0[row + i] * ctx[i];
            z[o] = Gelu(s);
        }
        float mu = 0f;
        for (int i = 0; i < HM; i++) mu += z[i];
        mu /= HM;
        float variance = 0f;
        for (int i = 0; i < HM; i++) { float q = z[i] - mu; variance += q * q; }
        variance /= HM;
        float inv = 1f / MathF.Sqrt(variance + 1e-5f);
        for (int i = 0; i < HM; i++) z[i] = (z[i] - mu) * inv * lnW[i] + lnB[i];
        for (int o = 0; o < HH; o++)
        {
            float s = headB1[o];
            int row = o * HM;
            for (int i = 0; i < HM; i++) s += headW1[row + i] * z[i];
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

    void GruStep(float[] xIn, int xo, float[] wih, short[] whh, float[] whhScale,
                 float[] bih, float[] bhh, float[] outH, int outOff)
    {
        int H = HG, vf = Vector<float>.Count, vs = Vector<short>.Count;
        // input projection: float32, SIMD
        for (int o = 0; o < 3 * H; o++)
        {
            int ri = o * C;
            var acc = Vector<float>.Zero;
            int i = 0;
            for (; i <= C - vf; i += vf) acc += new Vector<float>(wih, ri + i) * new Vector<float>(xIn, xo + i);
            float a = bih[o];
            for (int k = 0; k < vf; k++) a += acc[k];
            for (; i < C; i++) a += wih[ri + i] * xIn[xo + i];
            gi[o] = a;
        }
        // recurrence: int8 x int8 -> int32, widened to int32 vectors before accumulation
        for (int o = 0; o < 3 * H; o++)
        {
            int row = o * H, i = 0, sum = 0;
            for (; i <= H - vs; i += vs)
            {
                var product = new Vector<short>(whh, row + i) * new Vector<short>(hq, i);
                Vector.Widen(product, out Vector<int> lo, out Vector<int> hi);
                sum += Vector.Dot(lo, Vector<int>.One) + Vector.Dot(hi, Vector<int>.One);
            }
            for (; i < H; i++) sum += whh[row + i] * hq[i];
            gh[o] = sum * (SH * whhScale[o]) + bhh[o];
        }
        for (int o = 0; o < H; o++)
        {
            float r = Sigmoid(gi[o] + gh[o]);
            float zz = Sigmoid(gi[H + o] + gh[H + o]);
            float n = MathF.Tanh(gi[2 * H + o] + r * gh[2 * H + o]);
            float value = (1f - zz) * n + zz * hState[o];
            hState[o] = value;
            float q = MathF.Round(value / SH);
            if (q > 127f) q = 127f; else if (q < -127f) q = -127f;
            hq[o] = (short)q;
            outH[outOff + o] = value;
        }
    }
}
