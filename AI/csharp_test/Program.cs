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
        string dir = args.Length > 0 ? args[0] : "../export";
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
}
