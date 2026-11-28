using System;
using System.Diagnostics;
using System.Numerics;

class Bench
{
    public static void Run()
    {
        const int H = 96, OUT = 3 * H, REP = 4000;
        var rng = new Random(1);
        var wf = new float[OUT * H];
        var hf = new float[H];
        var wi = new sbyte[OUT * H];
        var hi = new sbyte[H];
        for (int i = 0; i < wf.Length; i++) { wf[i] = (float)(rng.NextDouble() * 2 - 1); wi[i] = (sbyte)(rng.Next(255) - 127); }
        for (int i = 0; i < hf.Length; i++) { hf[i] = (float)(rng.NextDouble() * 2 - 1); hi[i] = (sbyte)(rng.Next(255) - 127); }

        var ws = Array.ConvertAll(wi, b => (short)b);
        var hs = Array.ConvertAll(hi, b => (short)b);

        double t;

        t = Time(() => { for (int r = 0; r < REP; r++) ScalarFloat(wf, hf, OUT, H); }, REP);
        Console.WriteLine($"scalar float     {t:F3} ms / {OUT * H * REP / 1e6:F0}M MAC");

        t = Time(() => { for (int r = 0; r < REP; r++) SimdFloat(wf, hf, OUT, H); }, REP);
        Console.WriteLine($"Vector<float>    {t:F3} ms");

        t = Time(() => { for (int r = 0; r < REP; r++) ScalarInt8(wi, hi, OUT, H); }, REP);
        Console.WriteLine($"scalar int8      {t:F3} ms");

        t = Time(() => { for (int r = 0; r < REP; r++) SimdInt8(ws, hs, OUT, H); }, REP);
        Console.WriteLine($"Vector<short>8   {t:F3} ms");

        // checks
        float a = ScalarFloat(wf, hf, OUT, H), b = SimdFloat(wf, hf, OUT, H);
        int c = ScalarInt8(wi, hi, OUT, H), d = SimdInt8(ws, hs, OUT, H);
        Console.WriteLine($"check float {Math.Abs(a - b):E2}  int8 {Math.Abs(c - d)}");
    }

    static double Time(Action body, int reps)
    {
        for (int i = 0; i < 3; i++) body();
        var sw = Stopwatch.StartNew();
        body();
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds;
    }

    static float ScalarFloat(float[] w, float[] h, int outDim, int inDim)
    {
        float total = 0f;
        for (int o = 0; o < outDim; o++)
        {
            float s = 0f; int row = o * inDim;
            for (int i = 0; i < inDim; i++) s += w[row + i] * h[i];
            total += s;
        }
        return total;
    }

    static float SimdFloat(float[] w, float[] h, int outDim, int inDim)
    {
        float total = 0f;
        int v = Vector<float>.Count;
        for (int o = 0; o < outDim; o++)
        {
            int row = o * inDim, i = 0;
            var acc = Vector<float>.Zero;
            for (; i <= inDim - v; i += v)
                acc += new Vector<float>(w, row + i) * new Vector<float>(h, i);
            float s = 0f;
            for (int k = 0; k < v; k++) s += acc[k];
            for (; i < inDim; i++) s += w[row + i] * h[i];
            total += s;
        }
        return total;
    }

    static int ScalarInt8(sbyte[] w, sbyte[] h, int outDim, int inDim)
    {
        int total = 0;
        for (int o = 0; o < outDim; o++)
        {
            int s = 0, row = o * inDim;
            for (int i = 0; i < inDim; i++) s += w[row + i] * h[i];
            total += s;
        }
        return total;
    }

    static int SimdInt8(short[] w, short[] h, int outDim, int inDim)
    {
        int total = 0;
        int v = Vector<short>.Count;
        for (int o = 0; o < outDim; o++)
        {
            int row = o * inDim, i = 0, s = 0;
            for (; i <= inDim - v; i += v)
            {
                var product = new Vector<short>(w, row + i) * new Vector<short>(h, i);
                Vector.Widen(product, out Vector<int> lo, out Vector<int> hi);
                s += Vector.Dot(lo, Vector<int>.One) + Vector.Dot(hi, Vector<int>.One);
            }
            for (; i < inDim; i++) s += w[row + i] * h[i];
            total += s;
        }
        return total;
    }
}
