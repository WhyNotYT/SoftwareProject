// TapInference.cs - sensors -> fixed-rate hold-sampler -> first difference -> GRU -> confirm/cooldown decision,
// all on a background thread. Plain C# + UnityEngine only.
//
// Mirrors the training notebook exactly:
//   1. fixed grid at Fs Hz; at every tick take the LATEST accel and gyro sample (zero-order hold, no interpolation)
//   2. d[n] = x[n] - x[n-1] on all 6 channels (accel in g, gyro in rad/s)
//   3. divide by the per-channel scale stored in tapnet.bytes
//   4. GRU over the last W ticks (oldest first, h0 = 0), head on the final h, softmax
//   5. the net runs on every `inferStride`-th tick. First inference above `threshold` -> keep voting for
//      `confirmSamples` ticks -> fire the class with the largest summed probability -> `cooldownSamples` of silence
//
// Fs, W, stride, confirm, cooldown and the default threshold are read from the header of tapnet.bytes,
// so they cannot drift from the notebook. (Re-export the model with the v3 notebook.)
//
// Android 12+ caps sensors at 200 Hz unless the manifest has
//   <uses-permission android:name="android.permission.HIGH_SAMPLING_RATE_SENSORS"/>
// The model needs native sensor rate >= 2 * Fs (see the "accel/gyro Hz" readout in the debug screen).
using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using UnityEngine;

public class TapInference : MonoBehaviour
{
    // MUST match tapnet_meta.json "classes"
    public static readonly string[] Classes = { "none", "left", "right", "up", "down", "front" };
    public static int Fs = 200, W = 80;                       // overwritten from the model header in Start()
    public const int Ch = 6;

    public volatile float threshold = 0.6f;     // min probability to start a detection (header sets the tuned value)
    public volatile int cooldownSamples = 50;   // ticks between fires
    public volatile int confirmSamples = 6;     // ticks of voting after the first crossing
    public volatile int inferStride = 2;        // run the net every N-th tick (CPU vs. latency)
    public int sensorPeriodUs = 2500;           // ask Android for 400 Hz; the model samples it at Fs
    public string modelResource = "tapnet";     // Assets/Resources/tapnet.bytes

    public class Info                           // debug snapshot, filled by Fill()
    {
        public float[] probs = new float[Classes.Length];
        public float accHz, gyrHz, infMs, infHz, lagMs;
        public int tapCount, lastClass; public float lastProb;
        public string status = "";
    }

    // ---- shared state (guarded by `sync`) ----
    const int BufN = 256, Mask = BufN - 1;                    // ~640 ms of history at 400 Hz
    readonly object sync = new object();
    class Buf { public long[] t = new long[BufN]; public float[] v = new float[BufN * 3]; public int head, count; public long total; }
    readonly Buf[] bufs = { new Buf(), new Buf() };          // 0 = accel, 1 = gyro
    readonly Info info = new Info();

    Thread thread; volatile bool running; byte[] modelBytes;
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
            dst.tapCount = info.tapCount; dst.lastClass = info.lastClass; dst.lastProb = info.lastProb; dst.status = info.status;
        }
    }

    void SetStatus(string s) { lock (sync) info.status = s; }
    void AppendStatus(string s) { lock (sync) info.status += (info.status.Length > 0 ? " | " : "") + s; }

    void Start()
    {
        var ta = Resources.Load<TextAsset>(modelResource);
        if (ta == null) { SetStatus("Missing Resources/" + modelResource + ".bytes"); return; }
        modelBytes = ta.bytes;
        try
        {
            var c = TapNet.ReadHeader(modelBytes);                 // [version, Fs, W, stride, confirm, cooldown, threshold]
            Fs = (int)c[1]; W = (int)c[2]; inferStride = Mathf.Max(1, (int)c[3]);
            confirmSamples = (int)c[4]; cooldownSamples = (int)c[5]; threshold = c[6];
        }
        catch (Exception e) { SetStatus("Model header: " + e.Message); return; }
        #if UNITY_ANDROID && !UNITY_EDITOR
        try { StartSensors(); } catch (Exception e) { SetStatus("Sensor error: " + e.Message); return; }
        running = true;
        thread = new Thread(Run) { IsBackground = true, Name = "TapInference", Priority = System.Threading.ThreadPriority.AboveNormal };
        thread.Start();
        #else
        SetStatus("Run on an Android device (raw Android sensors are used).");
        #endif
    }

    void OnDestroy()
    {
        running = false;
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
        SetStatus("sensors:" + msg);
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
        }
    }

    // zero-order hold: newest sample with timestamp <= g (same as np.searchsorted(t, g, "right") - 1); caller holds lock
    static void Hold(Buf b, long g, float[] o, int off, float scale)
    {
        int idx = (b.head - 1) & Mask;
        for (int k = 0; k < b.count; k++)
        {
            idx = (b.head - 1 - k) & Mask;
            if (b.t[idx] <= g) break;                                // if none qualifies, idx ends on the oldest sample
        }
        for (int c = 0; c < 3; c++) o[off + c] = b.v[idx * 3 + c] * scale;
    }

    // ============================================================ inference thread
    void Run()
    {
        int fs = Fs, w = W;
        TapNet net;
        try { net = new TapNet(modelBytes, Classes.Length); }
        catch (Exception e) { SetStatus("Model load failed: " + e.Message); return; }
        AppendStatus("GRU H=" + net.H + " hid=" + net.Hid + " W=" + w + " Fs=" + fs);

        var ring = new float[w * Ch];                              // time-major: ring[slot*Ch + c], already divided by scale
        var smp = new float[Ch]; var prev = new float[Ch]; var sum = new float[Classes.Length];
        int head = 0, filled = 0, tick = 0, lastFireTick = -1000000, sinceInfer = 1000, taps = 0;
        int pendEnd = 0, pendCnt = 0, infCount = 0; bool pending = false, prevInit = false;
        long step = 1000000000L / fs, grid = 0; bool started = false;
        long lastAcc = 0, lastGyr = 0; var clock = Stopwatch.StartNew(); long lastRateMs = 0; float infEma = 0;
        var sw = new Stopwatch();

        while (running)
        {
            long common; bool got = false, resync = false, caught = true; float lagMs = 0;
            lock (sync)
            {
                if (bufs[0].count < 2 || bufs[1].count < 2) common = -1;
                else
                {
                    common = Math.Min(bufs[0].t[(bufs[0].head - 1) & Mask], bufs[1].t[(bufs[1].head - 1) & Mask]);
                    if (!started) { grid = common; started = true; }
                    if (common - grid > 300000000L) { grid = common - step; resync = true; }   // starved >300 ms: skip ahead
                    long next = grid + step;
                    if (next <= common)
                    {
                        Hold(bufs[0], next, smp, 0, 1f / 9.80665f);            // m/s^2 -> g (same as training)
                        Hold(bufs[1], next, smp, 3, 1f);                       // rad/s
                        grid = next; got = true; lagMs = (common - grid) / 1e6f;
                        caught = grid + step > common;                         // no further tick is waiting
                    }
                }
            }
            if (resync) { filled = 0; prevInit = false; pending = false; }     // a gap would corrupt the first difference
            if (!got) { Thread.Sleep(1); continue; }

            // first difference: d[n] = x[n] - x[n-1]; the very first sample only seeds `prev` (training never uses d[0])
            if (!prevInit) { Array.Copy(smp, prev, Ch); prevInit = true; continue; }
            for (int c = 0; c < Ch; c++) { float cur = smp[c]; ring[head * Ch + c] = (cur - prev[c]) / net.Scale[c]; prev[c] = cur; }
            head = (head + 1) % w; if (filled < w) filled++; tick++; sinceInfer++;

            // Run the net only when this tick is the newest available one. If a burst of sensor events left several
            // ticks queued, they are just ingested (cheap) and the net runs on the last one, so inference time can
            // never make the sampler fall behind.
            int stride = Math.Max(1, inferStride);
            if (filled >= w && caught && sinceInfer >= stride)
            {
                sinceInfer = 0; infCount++;
                sw.Restart(); var p = net.Forward(ring, head, w); sw.Stop();   // oldest sample is at slot `head`
                infEma = infEma * 0.95f + (float)sw.Elapsed.TotalMilliseconds * 0.05f;

                int best = 0; for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
                bool fire = false;
                if (pending)
                {
                    for (int i = 1; i < p.Length; i++) sum[i] += p[i]; pendCnt++;
                    if (tick + stride > pendEnd) { pending = false; fire = true; }  // no later inference fits in the vote window
                }
                else if (best != 0 && p[best] > threshold && tick - lastFireTick >= cooldownSamples)
                {
                    for (int i = 1; i < p.Length; i++) sum[i] = p[i];
                    pendCnt = 1; pendEnd = tick + Math.Max(0, confirmSamples);
                    if (tick + stride > pendEnd) fire = true; else pending = true;
                }

                int fc = 0; float fp = 0;
                if (fire)
                {
                    fc = 1; for (int i = 2; i < sum.Length; i++) if (sum[i] > sum[fc]) fc = i;
                    fp = sum[fc] / pendCnt; lastFireTick = tick; taps++;
                }

                lock (sync)
                {
                    Array.Copy(p, info.probs, p.Length); info.infMs = infEma; info.lagMs = lagMs;
                    if (fire) { info.tapCount = taps; info.lastClass = fc; info.lastProb = fp; }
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
}

// GRU classifier, mirror of the notebook's TapGRU (dropout does not exist at inference).
// File: [int n][n floats] x (header, scale, W_ih, W_hh, b_ih, b_hh, W1, b1, W2, b2)
//   header = [2 (version), Fs, W, stride, confirm, cooldown, threshold]
//   H and hid are derived from the tensor sizes.
// Gate order is PyTorch's r, z, n:
//   r = s(Wir x + bir + Whr h + bhr)    z = s(Wiz x + biz + Whz h + bhz)
//   n = tanh(Win x + bin + r * (Whn h + bhn))     h = (1 - z) * n + z * h
sealed class TapNet
{
    const int Ch = TapInference.Ch;
    public readonly int H, Hid, NCls;
    public readonly float[] Scale;
    readonly float[] wih, whh, bih, bhh, w1, b1, w2, b2;
    readonly float[] h, gi, gh, hid, logits;

    public static float[] ReadHeader(byte[] data)
    {
        using (var r = new BinaryReader(new MemoryStream(data)))
        {
            var c = Rd(r, -1);
            if (c.Length != 7 || c[0] != 2f) throw new Exception("old tapnet.bytes format; re-export with the v3 notebook");
            return c;
        }
    }

    public TapNet(byte[] data, int nCls)
    {
        using (var r = new BinaryReader(new MemoryStream(data)))
        {
            Rd(r, 7);                                                // header, already applied
            Scale = Rd(r, Ch);
            wih = Rd(r, -1); whh = Rd(r, -1); bih = Rd(r, -1); bhh = Rd(r, -1);
            w1 = Rd(r, -1); b1 = Rd(r, -1); w2 = Rd(r, -1); b2 = Rd(r, -1);
        }
        H = bih.Length / 3; Hid = b1.Length; NCls = b2.Length;
        if (bih.Length != 3 * H || bhh.Length != 3 * H || wih.Length != 3 * H * Ch || whh.Length != 3 * H * H ||
            w1.Length != Hid * H || w2.Length != NCls * Hid)
            throw new Exception("tensor sizes inconsistent (wrong file or Ch?)");
        if (NCls != nCls) throw new Exception("model has " + NCls + " classes, TapInference.Classes has " + nCls);
        h = new float[H]; gi = new float[3 * H]; gh = new float[3 * H]; hid = new float[Hid]; logits = new float[NCls];
    }

    static float[] Rd(BinaryReader r, int expect)
    {
        int n = r.ReadInt32();
        if (expect >= 0 && n != expect) throw new Exception("size mismatch " + n + " vs " + expect + " (model/config differ?)");
        var a = new float[n]; var bytes = r.ReadBytes(n * 4); Buffer.BlockCopy(bytes, 0, a, 0, bytes.Length); return a;
    }

    static float Sig(float x) { return 1f / (1f + (float)Math.Exp(-x)); }

    // ring: time-major [slot*Ch + c], values already first-differenced and divided by Scale. Oldest sample at slot `head`.
    public float[] Forward(float[] ring, int head, int W)
    {
        Array.Clear(h, 0, H);
        int H3 = 3 * H;
        for (int t = 0; t < W; t++)
        {
            int xb = ((head + t) % W) * Ch;
            for (int r = 0; r < H3; r++)
            {
                float a = bih[r]; int wb = r * Ch;
                for (int c = 0; c < Ch; c++) a += wih[wb + c] * ring[xb + c];
                gi[r] = a;
                float g = bhh[r]; wb = r * H;
                for (int j = 0; j < H; j++) g += whh[wb + j] * h[j];
                gh[r] = g;
            }
            for (int j = 0; j < H; j++)
            {
                float rg = Sig(gi[j] + gh[j]), zg = Sig(gi[H + j] + gh[H + j]);
                float ng = (float)Math.Tanh(gi[2 * H + j] + rg * gh[2 * H + j]);
                h[j] = (1f - zg) * ng + zg * h[j];
            }
        }

        for (int o = 0; o < Hid; o++)
        {
            float s = b1[o]; int wb = o * H;
            for (int j = 0; j < H; j++) s += w1[wb + j] * h[j];
            hid[o] = s > 0f ? s : 0f;
        }
        float max = float.MinValue;
        for (int o = 0; o < NCls; o++)
        {
            float s = b2[o]; int wb = o * Hid;
            for (int j = 0; j < Hid; j++) s += w2[wb + j] * hid[j];
            logits[o] = s; if (s > max) max = s;
        }
        float sum = 0;
        for (int i = 0; i < NCls; i++) { logits[i] = (float)Math.Exp(logits[i] - max); sum += logits[i]; }
        for (int i = 0; i < NCls; i++) logits[i] /= sum;
        return logits;
    }
}
