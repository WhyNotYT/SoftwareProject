using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;

class Program
{
    class Parity
    {
        public float[][][] inputs { get; set; }
        public float[][] logits_all { get; set; }
        public string[] classes { get; set; }
        public int window { get; set; }
        public int fs { get; set; }
    }

    static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "bench") { Bench.Run(); return 0; }
        string dir = args.Length > 0 ? args[0] : "../export";
        string v13 = Path.Combine(dir, "tapnet_v13.bytes");
        if (File.Exists(v13)) return RunV13(dir, v13);
        string v12i = Path.Combine(dir, "tapnet_v12_int8.bytes");
        string v12 = Path.Combine(dir, "tapnet_v12.bytes");
        if (File.Exists(v12i) && File.Exists(v12)) return RunV12Both(dir, v12, v12i);
        if (File.Exists(v12)) return RunV12(dir, v12);
        string v11 = Path.Combine(dir, "tapnet_v11.bytes");
        if (File.Exists(v11)) return RunV11(dir, v11);
        var net = new TapNet(File.ReadAllBytes(Path.Combine(dir, "tapnet.bytes")));
        Console.WriteLine($"model: Fs={net.Fs} Hz W={net.W} classes={net.NCls} branches=" +
                          $"{(net.UseGru ? (net.Bidir ? "BiGRU" : "GRU") : "")}{(net.UseMlp ? "+MLP" : "")} " +
                          $"delay={net.DelayMs:F0}ms thr={net.Thr:F3} peak={net.PeakRun:F0}/{net.PeakFloor:F0}");

        var opt = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        var p = JsonSerializer.Deserialize<Parity>(File.ReadAllText(Path.Combine(dir, "parity_vector.json")), opt);
        if (p?.inputs == null || p.logits_all == null) { Console.WriteLine("parity file missing inputs"); return 2; }
        int n = Math.Min(p.inputs.Length, p.logits_all.Length);
        double max = 0; int worst = -1, worstJ = -1;
        for (int i = 0; i < n; i++)
        {
            var flat = p.inputs[i].SelectMany(row => row).ToArray();
            var got = net.ForwardLogits(flat);
            for (int j = 0; j < got.Length; j++)
            {
                double d = Math.Abs(got[j] - p.logits_all[i][j]);
                if (d > max) { max = d; worst = i; worstJ = j; }
            }
        }
        Console.WriteLine($"parity: max |C# - torch| = {max:E3} over {n} windows (worst window {worst}, logit {worstJ})");

        var R = p.inputs[0].SelectMany(row => row).ToArray();
        var probs = net.Forward(R);
        Console.WriteLine("first window probs: " + string.Join(", ", probs.Select((v, i) => $"{p.classes[i]} {v:F3}")));

        for (int i = 0; i < 20; i++) net.Forward(R);
        var sw = Stopwatch.StartNew();
        const int iters = 200;
        for (int i = 0; i < iters; i++) net.Forward(R);
        sw.Stop();
        Console.WriteLine($"speed: {sw.Elapsed.TotalMilliseconds / iters:F2} ms/window (desktop CPU, single thread)");
        return max < 1e-3 ? 0 : 1;
    }

    static int RunV13(string dir, string modelPath)
    {
        var net = new TapNetV13(File.ReadAllBytes(modelPath));
        Console.WriteLine($"v13 model: Fs={net.Fs} grid={net.GridN} classes={net.NCls} " +
                          $"BiGRU({net.HG})x{net.NLayers} pool={(net.Pool == 1 ? "attn+mean+max" : "attn")} " +
                          $"-> MLP({net.HM})x{net.NMLP} -> {net.HH} delay={net.DelayMs:F0}ms " +
                          $"thr={net.Thr:F3} inLn={net.InLn}");

        var opt = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        var p = JsonSerializer.Deserialize<Parity>(
            File.ReadAllText(Path.Combine(dir, "parity_vector_v13.json")), opt);
        if (p?.inputs == null || p.logits_all == null) { Console.WriteLine("parity file missing inputs"); return 2; }

        int n = Math.Min(p.inputs.Length, p.logits_all.Length);
        double maxProb = 0; int worst = -1, worstJ = -1;
        for (int i = 0; i < n; i++)
        {
            var flat = p.inputs[i].SelectMany(row => row).ToArray();
            var probs = net.Forward(flat);
            for (int j = 0; j < probs.Length; j++)
            {
                double d = Math.Abs(probs[j] - p.logits_all[i][j]);
                if (d > maxProb) { maxProb = d; worst = i; worstJ = j; }
            }
        }
        Console.WriteLine($"parity: max |C# - numpy| = {maxProb:E3} over {n} windows " +
                          $"(worst window {worst}, class {worstJ})");

        var R = p.inputs[0].SelectMany(row => row).ToArray();
        var first = net.Forward(R);
        Console.WriteLine("first window probs: " + string.Join(", ", first.Select((v, i) => $"{p.classes[i]} {v:F3}")));

        for (int i = 0; i < 50; i++) net.Forward(R);
        var sw = Stopwatch.StartNew();
        const int iters = 500;
        for (int i = 0; i < iters; i++) net.Forward(R);
        sw.Stop();
        Console.WriteLine($"speed: {sw.Elapsed.TotalMilliseconds / iters:F3} ms/window (desktop CPU, single thread, Release)");
        return maxProb < 1e-4 ? 0 : 1;
    }

    static int RunV12Both(string dir, string fp32Path, string int8Path)
    {
        var fp = new TapNetV12(File.ReadAllBytes(fp32Path));
        var q8 = new TapNetV12Int8(File.ReadAllBytes(int8Path));
        Console.WriteLine($"v12 fp32 : BiGRU({fp.HG})->MLP({fp.HM})x{fp.NMLP}->{fp.HH}, grid {fp.GridN}");
        Console.WriteLine($"v12 int8 : BiGRU({q8.HG})->MLP({q8.HM})->{q8.HH}, grid {q8.GridN}, s_h={q8.SH:F5}");

        var opt = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        var p = JsonSerializer.Deserialize<Parity>(
            File.ReadAllText(Path.Combine(dir, "parity_vector_v12.json")), opt);
        if (p?.inputs == null || p.logits_all == null) { Console.WriteLine("parity file missing inputs"); return 2; }

        int n = Math.Min(p.inputs.Length, p.logits_all.Length);
        double maxFp = 0, maxQ8 = 0; int flips = 0;
        for (int i = 0; i < n; i++)
        {
            var flat = p.inputs[i].SelectMany(row => row).ToArray();
            var a = fp.Forward(flat);
            var b = q8.Forward(flat);
            for (int j = 0; j < a.Length; j++)
            {
                maxFp = Math.Max(maxFp, Math.Abs(a[j] - p.logits_all[i][j]));
                maxQ8 = Math.Max(maxQ8, Math.Abs(b[j] - p.logits_all[i][j]));
            }
            int ia = Array.IndexOf(a, a.Max()), ib = Array.IndexOf(b, b.Max());
            if (ia != ib) flips++;
        }
        Console.WriteLine($"fp32 parity vs numpy: {maxFp:E3} over {n} windows");
        Console.WriteLine($"int8 error vs numpy:  {maxQ8:E3}, arg-max flips {flips}/{n}");

        var R = p.inputs[0].SelectMany(row => row).ToArray();
        for (int i = 0; i < 100; i++) { fp.Forward(R); q8.Forward(R); }
        var sw = Stopwatch.StartNew();
        const int iters = 500;
        for (int i = 0; i < iters; i++) fp.Forward(R);
        sw.Stop();
        double msFp = sw.Elapsed.TotalMilliseconds / iters;
        sw.Restart();
        for (int i = 0; i < iters; i++) q8.Forward(R);
        sw.Stop();
        double msQ8 = sw.Elapsed.TotalMilliseconds / iters;
        Console.WriteLine($"speed: fp32 {msFp:F3} ms/window, int8 {msQ8:F3} ms/window " +
                          $"({msFp / msQ8:F2}x) desktop CPU single thread");
        return (maxFp < 1e-4) ? 0 : 1;
    }

    static int RunV12(string dir, string modelPath)
    {
        var net = new TapNetV12(File.ReadAllBytes(modelPath));
        Console.WriteLine($"v12 model: Fs={net.Fs} Hz grid={net.GridN} W={net.W} classes={net.NCls} " +
                          $"BiGRU({net.HG})->MLP({net.HM})x{net.NMLP}->{net.HH} delay={net.DelayMs:F0}ms " +
                          $"thr={net.Thr:F3} peak={net.PeakRun:F0}/{net.PeakFloor:F0}");

        var opt = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        var p = JsonSerializer.Deserialize<Parity>(
            File.ReadAllText(Path.Combine(dir, "parity_vector_v12.json")), opt);
        if (p?.inputs == null || p.logits_all == null) { Console.WriteLine("parity file missing inputs"); return 2; }

        int n = Math.Min(p.inputs.Length, p.logits_all.Length);
        double maxProb = 0; int worst = -1, worstJ = -1;
        for (int i = 0; i < n; i++)
        {
            var flat = p.inputs[i].SelectMany(row => row).ToArray();
            var probs = net.Forward(flat);
            for (int j = 0; j < probs.Length; j++)
            {
                double d = Math.Abs(probs[j] - p.logits_all[i][j]);
                if (d > maxProb) { maxProb = d; worst = i; worstJ = j; }
            }
        }
        Console.WriteLine($"parity: max |C# - numpy| = {maxProb:E3} over {n} windows " +
                          $"(worst window {worst}, class {worstJ})");

        var R = p.inputs[0].SelectMany(row => row).ToArray();
        var first = net.Forward(R);
        Console.WriteLine("first window probs: " + string.Join(", ", first.Select((v, i) => $"{p.classes[i]} {v:F3}")));

        for (int i = 0; i < 50; i++) net.Forward(R);
        var sw = Stopwatch.StartNew();
        const int iters = 500;
        for (int i = 0; i < iters; i++) net.Forward(R);
        sw.Stop();
        Console.WriteLine($"speed: {sw.Elapsed.TotalMilliseconds / iters:F3} ms/window (desktop CPU, single thread)");
        return maxProb < 1e-4 ? 0 : 1;
    }

    static int RunV11(string dir, string modelPath)
    {
        var net = new TapNetV11(File.ReadAllBytes(modelPath));
        Console.WriteLine($"v11 model: Fs={net.Fs} Hz W={net.W} classes={net.NCls} " +
                          $"BiGRU({net.HG})+MLP({net.HM}) delay={net.DelayMs:F0}ms thr={net.Thr:F3} " +
                          $"peak={net.PeakRun:F0}/{net.PeakFloor:F0}");

        var opt = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        var p = JsonSerializer.Deserialize<Parity>(
            File.ReadAllText(Path.Combine(dir, "parity_vector_v11.json")), opt);
        if (p?.inputs == null || p.logits_all == null) { Console.WriteLine("parity file missing inputs"); return 2; }

        int n = Math.Min(p.inputs.Length, p.logits_all.Length);
        double maxProb = 0; int worst = -1, worstJ = -1;
        for (int i = 0; i < n; i++)
        {
            var flat = p.inputs[i].SelectMany(row => row).ToArray();
            var probs = net.Forward(flat);
            for (int j = 0; j < probs.Length; j++)   // the json reference holds probabilities
            {
                double d = Math.Abs(probs[j] - p.logits_all[i][j]);
                if (d > maxProb) { maxProb = d; worst = i; worstJ = j; }
            }
        }
        Console.WriteLine($"parity: max |C# - numpy| = {maxProb:E3} over {n} windows " +
                          $"(worst window {worst}, class {worstJ})");

        var R = p.inputs[0].SelectMany(row => row).ToArray();
        var first = net.Forward(R);
        Console.WriteLine("first window probs: " + string.Join(", ", first.Select((v, i) => $"{p.classes[i]} {v:F3}")));

        for (int i = 0; i < 50; i++) net.Forward(R);
        var sw = Stopwatch.StartNew();
        const int iters = 500;
        for (int i = 0; i < iters; i++) net.Forward(R);
        sw.Stop();
        Console.WriteLine($"speed: {sw.Elapsed.TotalMilliseconds / iters:F3} ms/window (desktop CPU, single thread)");
        return maxProb < 1e-4 ? 0 : 1;
    }
}
