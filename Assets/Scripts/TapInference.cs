// TapInference.cs - peak-gated tap classifier (TapNet v9: BiGRU + MLP hybrid, f32).
//
//   sensors -> ring buffers -> PeakDetector (accel only, every sample, cheap)      threshold = peakThreshold
//                                  |  peak found (and outside the cooldown)
//                                  v
//              wait until the window end (impact + 60 ms) has arrived in BOTH sensor streams
//                                  |
//                                  v
//              zero-order-hold both sensors onto a fixed 400 Hz grid (W+1 raw samples) -> TapNet (once) -> softmax
//                                  |
//                                  v
//              accepted if prob >= threshold (the model has no `none` class; low-confidence triggers are rejected)
//
// Two separate sensitivities:
//   peakThreshold : the TAP DETECTOR's derivative threshold (m/s^3). Only if the accel derivative crosses it is the net
//                   invoked at all. LOWER = lighter taps reach the net (and more non-tap triggers, which the net rejects).
//   threshold     : the MODEL's minimum class probability to accept the result.
// Both start from the values picked on validation data (stored in the model file); change them freely
// (peakThreshold should stay >= the training floor shown in the status line).
//
// Model file: Assets/Resources/tapnet.bytes (the exporter writes it; settings are in its header).
// Little-endian, for each array an int32 element count then float32 values; see TapNet below.
//
// Android 12+ caps sensors at 200 Hz unless the manifest has
//     <uses-permission android:name="android.permission.HIGH_SAMPLING_RATE_SENSORS"/>
// (the recordings were ~400 Hz; the detector and the model grid are tuned for that rate).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using UnityEngine;

public class TapInference : MonoBehaviour
{
    // MUST match the model file's classes.  TapClass0.. are all accepted classes; there is no `none`
    // output: an ambiguous/OOD trigger is rejected by `threshold` on the softmax maximum.
    public static readonly string[] Classes = { "left", "right", "up", "down", "front" };
    public const int TapClass0 = 0;
    public const int Ch = 6;

    // ---- tunables ----
    // "Fs" is only the UI tick base: 1 tick = 1/Fs s = 20 ms. TapDebugUI converts ticks -> ms with it. The model's own grid rate comes from the model file.
    public static int Fs = 50;
    public volatile float peakThreshold = 350f;   // TAP DETECTOR sensitivity, m/s^3 (lower = lighter taps trigger). Unity default; set useModelPeakThreshold to take the file's value
    public volatile float threshold = 0.8f;       // MODEL: min softmax probability to accept a tap (Unity default; set useModelThreshold to take the file's value)
    public volatile int cooldownSamples = 13;     // [ticks] ignore new peaks this long after the previous impact  (13 = 260 ms)
    public volatile int confirmSamples = 3;       // [ticks] window end = impact + this; clamped to the trained 20..100 ms  (3 = 60 ms)
    public volatile int inferStride = 1;          // [unused: the net runs once per peak; kept so older UI code compiles]
    public bool useModelDefaults = true;          // true = take delay / cooldown (and the thresholds if their use flags are on) from the model file at start
    public bool useModelPeakThreshold = false;    // true = also take the model file's detector threshold (250 m/s^3) instead of the Unity default 350
    public bool useModelThreshold = false;        // true = also take the model file's calibrated threshold (0.20) instead of the Unity default 0.80
    public int sensorPeriodUs = 2500;             // ask Android for 400 Hz
    public string modelName = "tapnet";           // Resources/<modelName>.bytes

    public class Info                             // debug snapshot, filled by Fill()
    {
        public float[] probs = new float[Classes.Length];   // net output of the LAST classified peak (zeros until the first)
        public float accHz, gyrHz;                           // native sensor rates
        public float infMs;                                  // window extraction + net time for one classification
        public float infHz;                                  // classifications per second (0 while idle - that is the point)
        public float lagMs;                                  // how far behind the sensor stream the result was produced
        public int tapCount, lastClass; public float lastProb;   // accepted taps
        public int peakCount, gridHz;                        // detector fires, grid rate of the model
        public string status = "";
    }

    // ---- shared state (guarded by `sync`) ----
    const int BufN = 512, Mask = BufN - 1;                    // ~1.3 s of history at 400 Hz (window + delay is ~0.5 s)
    readonly object sync = new object();
    class Buf { public long[] t = new long[BufN]; public float[] v = new float[BufN * 3]; public int head, count; public long total; }
    readonly Buf[] bufs = { new Buf(), new Buf() };          // 0 = accel (m/s^2), 1 = gyro (rad/s)
    readonly Info info = new Info();
    long ver;                                                 // bumped on every sample; wakes the worker
    string sensorMsg = "", eventMsg = "", loadMsg = "";

    TapNet net;
    Thread thread; volatile bool running;
    float[] R;                                                // raw window scratch (worker thread only)
    readonly Stopwatch swInf = new Stopwatch();
    float infEma; int infCount, taps;                         // worker thread only
    #if UNITY_ANDROID && !UNITY_EDITOR
    AndroidJavaObject sm; readonly AndroidJavaObject[] hts = new AndroidJavaObject[2], handlers = new AndroidJavaObject[2];
    readonly SensorProxy[] listeners = new SensorProxy[2];
    #endif

    public void Fill(Info dst)
    {
        lock (sync)
        {
            Array.Copy(info.probs, dst.probs, info.probs.Length);
            dst.accHz = info.accHz; dst.gyrHz = info.gyrHz; dst.infMs = info.infMs; dst.infHz = info.infHz; dst.lagMs = info.lagMs;
            dst.tapCount = info.tapCount; dst.lastClass = info.lastClass; dst.lastProb = info.lastProb;
            dst.peakCount = info.peakCount; dst.gridHz = info.gridHz; dst.status = info.status;
        }
    }

    // ---- status text (call with `sync` held) ----
    float DelayMs() { return Mathf.Clamp(confirmSamples * 1000f / Fs, TapNet.DelayMinMs, TapNet.DelayMaxMs); }
    void RebuildStatus()
    {
        var parts = new List<string>();
        if (sensorMsg.Length > 0) parts.Add(sensorMsg);
        if (loadMsg.Length > 0) parts.Add(loadMsg);
        if (net != null)
        {
            parts.Add("Hybrid BiGRU+MLP f32, grid " + net.Fs + " Hz, window ends " + DelayMs().ToString("F0") + " ms after impact | peaks " + info.peakCount + " -> taps " + info.tapCount);
            if (!useModelPeakThreshold && Mathf.Abs(net.PeakRun - peakThreshold) > 1f)
                parts.Add("note: peakThreshold " + peakThreshold.ToString("F0") + " (Unity default; model file picked " + net.PeakRun.ToString("F0") + " - enable useModelPeakThreshold to use it)");
            if (!useModelThreshold && Mathf.Abs(net.Thr - threshold) > 1e-4f)
                parts.Add("note: threshold " + threshold.ToString("F2") + " (Unity default; model file picked " + net.Thr.ToString("F2") + " - enable useModelThreshold to use it)");
            if (peakThreshold < net.PeakFloor) parts.Add("note: peakThreshold " + peakThreshold.ToString("F0") + " is below the training floor " + net.PeakFloor.ToString("F0") + " (more false triggers than the net has seen)");
        }
        if (eventMsg.Length > 0) parts.Add(eventMsg);
        info.status = string.Join("\n", parts.ToArray());
    }
    void SetSensorMsg(string s) { lock (sync) { sensorMsg = s; RebuildStatus(); } }

    // ============================================================ lifecycle
    void Start()
    {
        var bin = Resources.Load<TextAsset>(modelName);
        if (bin == null) { lock (sync) { loadMsg = "Model load failed: missing Resources/" + modelName + ".bytes"; info.status = loadMsg; } return; }
        try
        {
            net = new TapNet(bin.bytes);
            if (net.NCls != Classes.Length) throw new Exception("model has " + net.NCls + " classes, TapInference.Classes has " + Classes.Length);
        }
        catch (Exception e) { lock (sync) { loadMsg = "Model load failed: " + e.Message; info.status = loadMsg; } return; }
        if (useModelDefaults)
        {
            if (useModelPeakThreshold) peakThreshold = net.PeakRun;   // otherwise keep the Unity default (350)
            if (useModelThreshold) threshold = net.Thr;               // otherwise keep the Unity default (0.80)
            confirmSamples = Mathf.Max(1, Mathf.RoundToInt(net.DelayMs * Fs / 1000f)); cooldownSamples = Mathf.Max(1, Mathf.RoundToInt(net.CoolMs * Fs / 1000f));
        }
        info.gridHz = net.Fs;
        R = new float[(net.W + 1) * Ch];
        #if UNITY_ANDROID && !UNITY_EDITOR
        try { StartSensors(); } catch (Exception e) { SetSensorMsg("Sensor error: " + e.Message); return; }
        StartWorker();
        #else
        SetSensorMsg("Run on an Android device (raw Android sensors are used).");
        #endif
    }

    void StartWorker()
    {
        running = true;
        thread = new Thread(Run) { IsBackground = true, Name = "TapInference", Priority = System.Threading.ThreadPriority.AboveNormal };
        thread.Start();
    }

    void OnDestroy()
    {
        running = false;
        lock (sync) Monitor.PulseAll(sync);
        if (thread != null) thread.Join(300);
        #if UNITY_ANDROID && !UNITY_EDITOR
        for (int i = 0; i < 2; i++)
        {
            try { if (listeners[i] != null) sm.Call("unregisterListener", listeners[i]); } catch { }
            try { hts[i]?.Call<bool>("quitSafely"); } catch { }
        }
        #endif
    }

    // ============================================================ sensors
    #if UNITY_ANDROID && !UNITY_EDITOR
    void StartSensors()
    {
        // cache JNI field ids once: the callback runs ~800x per second and must stay cheap
        IntPtr evCls = AndroidJNI.FindClass("android/hardware/SensorEvent");
        SensorProxy.fidTs = AndroidJNI.GetFieldID(evCls, "timestamp", "J");
        SensorProxy.fidVals = AndroidJNI.GetFieldID(evCls, "values", "[F");
        AndroidJNI.DeleteLocalRef(evCls);

        var act = new AndroidJavaClass("com.unity3d.player.UnityPlayer").GetStatic<AndroidJavaObject>("currentActivity");
        sm = act.Call<AndroidJavaObject>("getSystemService", "sensor");
        int[] types = { 1, 4 };                                       // ACCELEROMETER, GYROSCOPE
        string msg = "";
        for (int i = 0; i < 2; i++)
        {
            using (var s = sm.Call<AndroidJavaObject>("getDefaultSensor", types[i]))
            {
                if (s == null) { msg += (i == 0 ? " accel:n/a" : " gyro:n/a"); continue; }
                hts[i] = new AndroidJavaObject("android.os.HandlerThread", "TapSensor" + i);
                hts[i].Call("start");
                using (var looper = hts[i].Call<AndroidJavaObject>("getLooper"))
                handlers[i] = new AndroidJavaObject("android.os.Handler", looper);
                listeners[i] = new SensorProxy(this, i);
                bool ok = sm.Call<bool>("registerListener", listeners[i], s, sensorPeriodUs, handlers[i]);
                msg += (i == 0 ? " accel:" : " gyro:") + (ok ? "ok" : "FAILED");
            }
        }
        SetSensorMsg("sensors:" + msg);
    }

    class SensorProxy : AndroidJavaProxy
    {
        public static IntPtr fidTs, fidVals;
        readonly TapInference o; readonly int id;
        public SensorProxy(TapInference o, int id) : base("android.hardware.SensorEventListener") { this.o = o; this.id = id; }

        // Overriding Invoke skips AndroidJavaProxy's per-call reflection lookup, and raw JNI field reads skip
        // AndroidJavaObject.Get<T>'s name lookups. Both matter at 800 events/s (less garbage -> no GC stutter).
        public override AndroidJavaObject Invoke(string methodName, object[] args)
        {
            if (methodName == "onSensorChanged")
            {
                var ev = (AndroidJavaObject)args[0];
                try
                {
                    IntPtr raw = ev.GetRawObject();
                    long ts = AndroidJNI.GetLongField(raw, fidTs);
                    IntPtr arr = AndroidJNI.GetObjectField(raw, fidVals);
                    float[] v = AndroidJNI.FromFloatArray(arr);
                    AndroidJNI.DeleteLocalRef(arr);
                    o.Push(id, ts, v);
                }
                finally { ev.Dispose(); }
                return null;
            }
            if (methodName == "onAccuracyChanged")
            {
                for (int i = 0; i < args.Length; i++) { var a = args[i] as AndroidJavaObject; if (a != null) a.Dispose(); }
                return null;
            }
            return base.Invoke(methodName, args);                   // hashCode / equals / toString
        }
    }
    #endif

    void Push(int id, long t, float[] v)
    {
        var b = bufs[id];
        lock (sync)
        {
            b.t[b.head] = t; b.v[b.head * 3] = v[0]; b.v[b.head * 3 + 1] = v[1]; b.v[b.head * 3 + 2] = v[2];
            b.head = (b.head + 1) & Mask; if (b.count < BufN) b.count++; b.total++;
            ver++; Monitor.Pulse(sync);                              // wake the worker (it sleeps between samples)
        }
    }

    // native rate estimate from the newest samples; caller holds lock
    static float Rate(Buf b)
    {
        int m = Math.Min(b.count, 48); if (m < 2) return 0f;
        long tn = b.t[(b.head - 1) & Mask], to = b.t[(b.head - m) & Mask];
        return tn > to ? (m - 1) * 1e9f / (tn - to) : 0f;
    }

    // Zero-order hold onto the grid  endNs - (N-1-k)/fs , k = 0..N-1  (oldest first): the newest sample with
    // timestamp <= grid time (np.searchsorted(t, g, "right") - 1 in the notebook's make_windows). Writes R[k*Ch + off + c].
    // Returns true if the buffer did not reach back to the first grid time. Caller holds lock.
    static bool Extract(Buf b, long endNs, int fs, int N, float[] R, int off, float scale)
    {
        int idx = (b.head - 1) & Mask, pos = 0, avail = b.count; bool shortHist = false;
        for (int k = N - 1; k >= 0; k--)
        {
            long g = endNs - (long)Math.Round((N - 1 - k) * 1e9 / fs);
            while (pos < avail - 1 && b.t[idx] > g) { idx = (idx - 1) & Mask; pos++; }
            if (b.t[idx] > g) shortHist = true;                      // ran out of history: oldest sample is held
            int o = k * Ch + off, s = idx * 3;
            R[o] = b.v[s] * scale; R[o + 1] = b.v[s + 1] * scale; R[o + 2] = b.v[s + 2] * scale;
        }
        return shortHist;
    }

    // ============================================================ worker thread
    void Run()
    {
        var det = new PeakDetector();                                // PeakDetection.cs (Threshold is now a public field)
        var tmpT = new long[BufN]; var tmpV = new float[BufN * 3];
        long seenAcc = 0, seenVer = -1, t0 = 0, t1 = 0, t2 = 0; int nHist = 0, peaks = 0;
        bool pend = false; long pImpact = 0, pEnd = 0, pWall = 0; string pHint = null;
        long lastImpact = long.MinValue / 4;
        var clock = Stopwatch.StartNew(); long lastRateMs = 0, lastAcc = 0, lastGyr = 0;

        while (running)
        {
            int n; long newA, newG;
            lock (sync)
            {
                if (ver == seenVer && running) Monitor.Wait(sync, 20);
                seenVer = ver;
                var a = bufs[0]; n = (int)Math.Min(a.total - seenAcc, BufN);
                for (int k = 0; k < n; k++)
                {
                    int i = (a.head - n + k) & Mask;
                    tmpT[k] = a.t[i]; tmpV[k * 3] = a.v[i * 3]; tmpV[k * 3 + 1] = a.v[i * 3 + 1]; tmpV[k * 3 + 2] = a.v[i * 3 + 2];
                }
                seenAcc = a.total;
                newA = a.count > 0 ? a.t[(a.head - 1) & Mask] : long.MinValue;
                var g = bufs[1]; newG = g.count > 0 ? g.t[(g.head - 1) & Mask] : long.MinValue;
            }

            // ---- 1) peak detection on every new accel sample (m/s^2, the unit the detector threshold is in)
            det.Threshold = peakThreshold;                           // live-adjustable detector sensitivity
            for (int k = 0; k < n; k++)
            {
                long ts = tmpT[k]; t2 = t1; t1 = t0; t0 = ts; if (nHist < 3) nHist++;
                string lbl = det.ProcessDataPoint(new SensorDataPoint(ts, tmpV[k * 3], tmpV[k * 3 + 1], tmpV[k * 3 + 2]));
                if (lbl == null) continue;
                peaks++;
                // the detector decides on the CENTRE of its 5-sample history, i.e. the sample two back = the impact
                long impact = nHist >= 3 ? t2 : ts;
                long cdNs = (long)cooldownSamples * 1000000000L / Fs;
                bool take = !pend && impact - lastImpact >= cdNs;
                lock (sync)
                {
                    info.peakCount = peaks;
                    if (!take) { eventMsg = "peak '" + lbl + "' ignored (" + (pend ? "window pending" : "cooldown") + ")"; RebuildStatus(); }
                }
                if (!take) continue;
                pend = true; pImpact = impact; pHint = lbl; pWall = clock.ElapsedMilliseconds;
                pEnd = impact + (long)(DelayMs() * 1e6f); lastImpact = impact;
            }

            // ---- 2) once the window end has arrived in both streams, classify (the only place the net runs)
            if (pend)
            {
                long common = Math.Min(newA, newG);
                if (common >= pEnd) { Resolve(pImpact, pEnd, pHint, common); pend = false; }
                else if (clock.ElapsedMilliseconds - pWall > 600)
                {
                    lock (sync) { eventMsg = "peak dropped: sensor stream stalled"; RebuildStatus(); }
                    pend = false;
                }
            }

            long ms = clock.ElapsedMilliseconds;                               // rates once per second
            if (ms - lastRateMs >= 1000)
            {
                lock (sync)
                {
                    float dt = (ms - lastRateMs) / 1000f;
                    info.accHz = (bufs[0].total - lastAcc) / dt; info.gyrHz = (bufs[1].total - lastGyr) / dt;
                    info.infHz = infCount / dt; infCount = 0;
                    lastAcc = bufs[0].total; lastGyr = bufs[1].total;
                }
                lastRateMs = ms;
            }
        }
    }

    void Resolve(long impactNs, long endNs, string hint, long commonNs)
    {
        int fs = net.Fs, N = net.W + 1; bool shortHist; float ra, rg;
        swInf.Restart();
        lock (sync)
        {
            ra = Rate(bufs[0]); rg = Rate(bufs[1]);
            bool s0 = Extract(bufs[0], endNs, fs, N, R, 0, 1f / 9.80665f);     // m/s^2 -> g (same as training)
            bool s1 = Extract(bufs[1], endNs, fs, N, R, 3, 1f);                // rad/s
            shortHist = s0 || s1;
        }
        float[] p = net.Forward(R);
        swInf.Stop();
        float ms = (float)swInf.Elapsed.TotalMilliseconds;
        infEma = infEma == 0f ? ms : infEma * 0.8f + ms * 0.2f; infCount++;

        int best = 0; for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
        float thr = threshold;
        bool isTap = best >= TapClass0;
        bool accepted = isTap && p[best] >= thr;
        string verdict = accepted ? "ACCEPTED" : !isTap ? "rejected (" + Classes[best] + ")" : "rejected (< model threshold " + thr.ToString("F2") + ")";
        string text = "last peak: detector=" + hint + " net=" + Classes[best] + " " + (p[best] * 100f).ToString("F0") + "% " + verdict +
                      (shortHist ? " [short history]" : "") + (Math.Min(ra, rg) < 2f * net.Fs * 0.95f ? " [sensor rate low: " + Math.Min(ra, rg).ToString("F0") + " Hz]" : "");
        lock (sync)
        {
            Array.Copy(p, info.probs, p.Length);
            info.infMs = infEma; info.lagMs = (commonNs - endNs) / 1e6f + ms; info.gridHz = fs;
            if (accepted) { taps++; info.tapCount = taps; info.lastClass = best; info.lastProb = p[best]; }
            eventMsg = text; RebuildStatus();
        }
    }
}

// ================================================================ model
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
