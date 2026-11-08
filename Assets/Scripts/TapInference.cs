// TapInference.cs - peak-gated tap classifier (Train_v8 MLP, f32).
//
//   sensors -> ring buffers -> PeakDetector (accel only, every sample, cheap)      threshold = peakThreshold
//                                  |  peak found (and outside the cooldown)
//                                  v
//              wait until the window end (impact + ~60 ms) has arrived in BOTH sensor streams
//                                  |
//                                  v
//              zero-order-hold both sensors onto a fixed Fs grid (W+1 raw samples) -> MLP (once) -> softmax
//                                  |
//                                  v
//              accepted if the arg-max is a tap class (left/right/up/down/front) and prob >= threshold
//
// Two separate sensitivities:
//   peakThreshold : the TAP DETECTOR's derivative threshold (m/s^3). Only if the accel derivative crosses it is the net
//                   invoked at all. LOWER = lighter taps reach the net (and more non-tap triggers, which the net rejects).
//   threshold     : the MODEL's minimum class probability to accept the result.
// Both start from the values the notebook picked on validation data (stored in the model file); change them freely
// (peakThreshold should stay >= the training floor shown in the status line).
//
// Model file: Assets/Resources/tapnet.bytes (the notebook's export; nothing else is needed - settings are in its header).
// Little-endian, for each array an int32 element count then float32 values:
//   cfg[10] = {4, Fs, W, DELAY_MS, COOL_MS, MODEL_THR, nClasses, PEAK_RUN, PEAK_FLOOR, MODE}, scale[C], W1[h1*(W*C)], b1, W2[h2*h1], b2, W3[nc*h2], b3
//   MODE 0 = diff (C = 6), 1 = diff + window-demeaned raw (C = 12)
//
// Android 12+ caps sensors at 200 Hz unless the manifest has
//     <uses-permission android:name="android.permission.HIGH_SAMPLING_RATE_SENSORS"/>
// (the recordings were ~400 Hz; the detector's derivative threshold is tuned for that rate).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using UnityEngine;

public class TapInference : MonoBehaviour
{
    // MUST match the training notebook's CLASSES. Index >= TapClass0 are real taps; none (0) and slide (1) are rejected.
    public static readonly string[] Classes = { "none", "slide", "left", "right", "up", "down", "front" };
    public const int TapClass0 = 2;
    public const int Ch = 6;

    // ---- tunables ----
    // "Fs" is only the UI tick base: 1 tick = 1/Fs s = 20 ms. TapDebugUI converts ticks -> ms with it. The model's own grid rate comes from the model file.
    public static int Fs = 50;
    public volatile float peakThreshold = 1000f;  // TAP DETECTOR sensitivity, m/s^3 (lower = lighter taps trigger). Overwritten from the model file at load if useModelDefaults
    public volatile float threshold = 0.6f;       // MODEL: min softmax probability to accept a tap. Overwritten at load too
    public volatile int cooldownSamples = 13;     // [ticks] ignore new peaks this long after the previous impact  (13 = 260 ms)
    public volatile int confirmSamples = 3;       // [ticks] window end = impact + this; clamped to the trained 20..100 ms  (3 = 60 ms)
    public volatile int inferStride = 1;          // [unused: the net runs once per peak; kept so older UI code compiles]
    public bool useModelDefaults = true;          // true = take peakThreshold / threshold / delay / cooldown from the model file at start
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
            parts.Add("MLP f32, grid " + net.Fs + " Hz, window ends " + DelayMs().ToString("F0") + " ms after impact | peaks " + info.peakCount + " -> taps " + info.tapCount);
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
        try { net = new TapNet(bin.bytes); }
        catch (Exception e) { lock (sync) { loadMsg = "Model load failed: " + e.Message; info.status = loadMsg; } return; }
        if (useModelDefaults)
        {
            peakThreshold = net.PeakRun; threshold = net.Thr;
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
// Mirror of the notebook's TapMLP / np_forward:
//   R: (N = W+1) raw samples x 6 (accel g, gyro rad/s), oldest first
//   d[t] = R[t+1] - R[t]            r[t] = R[t+1] - mean(R[1..W])           MODE 0: x = d,  MODE 1: x = [d, r]
//   x = x / scale, flattened time-major;  x = relu(W1 x + b1);  x = relu(W2 x + b2);  logits = W3 x + b3;  softmax
sealed class TapNet
{
    public const float DelayMinMs = 20f, DelayMaxMs = 100f;     // the delay range the net was trained on
    public readonly int Fs, W, NCls, H1, H2, Mode, C; public readonly float DelayMs, CoolMs, Thr, PeakRun, PeakFloor;
    readonly float[] scale, w1, b1, w2, b2, w3, b3, x, a1, a2, probs, mean;

    public TapNet(byte[] data)
    {
        var arrs = new List<float[]>();
        using (var r = new BinaryReader(new MemoryStream(data)))
        {
            while (r.BaseStream.Position < r.BaseStream.Length)
            {
                int n = r.ReadInt32(); if (n < 0 || n > 10000000) throw new Exception("bad array size " + n);
                var raw = r.ReadBytes(n * 4); if (raw.Length != n * 4) throw new Exception("file truncated");
                var a = new float[n]; Buffer.BlockCopy(raw, 0, a, 0, raw.Length); arrs.Add(a);
            }
        }
        if (arrs.Count != 8) throw new Exception("expected 8 arrays (cfg, scale, W1, b1, W2, b2, W3, b3), got " + arrs.Count + " - export from Train_v8?");
        var cfg = arrs[0];
        if (cfg.Length < 10 || (int)cfg[0] != 4) throw new Exception("not a v8 gated MLP model (cfg[0] must be 4)");
        Fs = (int)cfg[1]; W = (int)cfg[2]; DelayMs = cfg[3]; CoolMs = cfg[4]; Thr = cfg[5]; NCls = (int)cfg[6]; PeakRun = cfg[7]; PeakFloor = cfg[8]; Mode = (int)cfg[9];
        if (NCls != TapInference.Classes.Length) throw new Exception("model has " + NCls + " classes, TapInference.Classes has " + TapInference.Classes.Length);
        if (Mode != 0 && Mode != 1) throw new Exception("unknown mode " + Mode);
        C = Mode == 0 ? 6 : 12;
        scale = arrs[1]; w1 = arrs[2]; b1 = arrs[3]; w2 = arrs[4]; b2 = arrs[5]; w3 = arrs[6]; b3 = arrs[7];
        H1 = b1.Length; H2 = b2.Length; int nin = W * C;
        if (scale.Length != C) throw new Exception("scale must have " + C + " entries");
        if (w1.Length != H1 * nin) throw new Exception("W1 size " + w1.Length + " != " + H1 + " x " + nin + " (window / mode mismatch)");
        if (w2.Length != H2 * H1) throw new Exception("W2 size mismatch");
        if (b3.Length != NCls || w3.Length != NCls * H2) throw new Exception("W3/b3 size mismatch");
        x = new float[nin]; a1 = new float[H1]; a2 = new float[H2]; probs = new float[NCls]; mean = new float[6];
    }

    // R: (W+1) x 6 raw samples (row-major, oldest first). Returns softmax probabilities (internal buffer, valid until the next call).
    public float[] Forward(float[] R)
    {
        int nin = x.Length;
        for (int c = 0; c < 6; c++) { float s = 0f; for (int t = 1; t <= W; t++) s += R[t * 6 + c]; mean[c] = s / W; }
        for (int t = 0; t < W; t++)
        {
            int row = (t + 1) * 6, xo = t * C;
            for (int c = 0; c < 6; c++)
            {
                x[xo + c] = (R[row + c] - R[row - 6 + c]) / scale[c];
                if (Mode == 1) x[xo + 6 + c] = (R[row + c] - mean[c]) / scale[6 + c];
            }
        }
        for (int o = 0; o < H1; o++)
        {
            float s = b1[o]; int wb = o * nin;
            for (int i = 0; i < nin; i++) s += w1[wb + i] * x[i];
            a1[o] = s > 0f ? s : 0f;
        }
        for (int o = 0; o < H2; o++)
        {
            float s = b2[o]; int wb = o * H1;
            for (int i = 0; i < H1; i++) s += w2[wb + i] * a1[i];
            a2[o] = s > 0f ? s : 0f;
        }
        float max = float.MinValue;
        for (int o = 0; o < NCls; o++)
        {
            float s = b3[o]; int wb = o * H2;
            for (int i = 0; i < H2; i++) s += w3[wb + i] * a2[i];
            probs[o] = s; if (s > max) max = s;
        }
        float sum = 0f;
        for (int o = 0; o < NCls; o++) { probs[o] = (float)Math.Exp(probs[o] - max); sum += probs[o]; }
        for (int o = 0; o < NCls; o++) probs[o] /= sum;
        return probs;
    }
}
