// CardboardTapRunner.cs
//
// Hidden runtime object created by CardboardTap. It owns the sensor stream, the peak
// detector and the TapNet worker thread. Events are queued by the worker and raised on
// the Unity main thread from Update().
using System;
using System.Collections.Concurrent;
using System.Threading;
using UnityEngine;
using Stopwatch = System.Diagnostics.Stopwatch;

/// <summary>Owns the active input backend. Created automatically; do not add manually.</summary>
internal sealed class CardboardTapRunner : MonoBehaviour
{
    const int BufferSize = 512;                 // ~1.3 s of history at 400 Hz
    const int BufferMask = BufferSize - 1;
    const int Channels = 6;                     // accel xyz + gyro xyz
    const int TapClassFirst = 1;                // model class 0 is "none"

    sealed class SensorBuffer
    {
        public readonly long[] Timestamp = new long[BufferSize];
        public readonly float[] Values = new float[BufferSize * Channels];
        public int Head;
        public int Count;
        public long Total;
    }

    struct TapEvent
    {
        public CardboardTap.Direction Direction;
        public float Confidence;
    }

#if UNITY_ANDROID && !UNITY_EDITOR
    static readonly float AccelToG = 1f / 9.80665f;

    readonly object sync = new object();
    readonly SensorBuffer[] buffers = { new SensorBuffer(), new SensorBuffer() };   // 0 = accel, 1 = gyro
    readonly ConcurrentQueue<TapEvent> events = new ConcurrentQueue<TapEvent>();

    long version;
    Thread worker;
    volatile bool running;

    TapNet net;
    float[] window;
    string modelLabel = CardboardTap.DefaultModelResource;

    AndroidJavaObject sensorManager;
    readonly AndroidJavaObject[] handlerThreads = new AndroidJavaObject[2];
    readonly AndroidJavaObject[] handlers = new AndroidJavaObject[2];
    readonly SensorProxy[] listeners = new SensorProxy[2];
#endif

    void Awake()
    {
        DontDestroyOnLoad(gameObject);
    }

    void Start()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        if (!LoadModel()) return;
        if (!StartSensors()) return;

        StartWorker();
        CardboardTap.SetRunning(true);
#else
        CardboardTap.SetStatus("Editor keyboard: W/A/S/D/F = tap, R = slide");
        CardboardTap.SetRunning(true);
#endif
    }

    void Update()
    {
        if (!CardboardTap.Enabled)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            while (events.TryDequeue(out _)) { }
#endif
            return;
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        // Slide detection on Android is still pending; only taps are queued here.
        while (events.TryDequeue(out TapEvent tap))
            CardboardTap.EmitTap(tap.Direction, tap.Confidence);
#else
        ReadKeyboard();
#endif
    }

    void OnDestroy()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        running = false;
        lock (sync) Monitor.PulseAll(sync);

        if (worker != null)
        {
            worker.Join(500);
            worker = null;
        }

        StopSensors();
#endif

        CardboardTap.SetRunning(false);
        CardboardTap.SetStatus("Stopped.");
    }

    // ============================================================ editor input
    static void ReadKeyboard()
    {
#if ENABLE_INPUT_SYSTEM
        var keyboard = UnityEngine.InputSystem.Keyboard.current;
        if (keyboard == null) return;

        if (keyboard.wKey.wasPressedThisFrame) Tap(CardboardTap.Direction.Top);
        if (keyboard.sKey.wasPressedThisFrame) Tap(CardboardTap.Direction.Bottom);
        if (keyboard.aKey.wasPressedThisFrame) Tap(CardboardTap.Direction.Left);
        if (keyboard.dKey.wasPressedThisFrame) Tap(CardboardTap.Direction.Right);
        if (keyboard.fKey.wasPressedThisFrame) Tap(CardboardTap.Direction.Front);
        if (keyboard.rKey.wasPressedThisFrame) CardboardTap.EmitSlide();
#elif ENABLE_LEGACY_INPUT_MANAGER
        if (Input.GetKeyDown(KeyCode.W)) Tap(CardboardTap.Direction.Top);
        if (Input.GetKeyDown(KeyCode.S)) Tap(CardboardTap.Direction.Bottom);
        if (Input.GetKeyDown(KeyCode.A)) Tap(CardboardTap.Direction.Left);
        if (Input.GetKeyDown(KeyCode.D)) Tap(CardboardTap.Direction.Right);
        if (Input.GetKeyDown(KeyCode.F)) Tap(CardboardTap.Direction.Front);
        if (Input.GetKeyDown(KeyCode.R)) CardboardTap.EmitSlide();
#endif
    }

    static void Tap(CardboardTap.Direction direction)
    {
        CardboardTap.EmitTap(direction, 1f);
    }

    // ============================================================ Android backend
#if UNITY_ANDROID && !UNITY_EDITOR
    bool LoadModel()
    {
        string resourceName = CardboardTap.ModelResourceName;
        if (string.IsNullOrEmpty(resourceName)) resourceName = CardboardTap.DefaultModelResource;

        var asset = Resources.Load<TextAsset>(resourceName);
        if (asset == null)
        {
            Fail("Missing model: Resources/" + resourceName + ".bytes");
            return false;
        }

        try
        {
            net = new TapNet(asset.bytes);
            if (net.NCls != 6)
                throw new Exception("expected 6 classes, found " + net.NCls);

            window = new float[(net.W + 1) * Channels];
        }
        catch (Exception exception)
        {
            Fail("Model load failed: " + exception.Message);
            return false;
        }

        modelLabel = resourceName;
        CardboardTap.SetStatus($"{modelLabel} | grid {net.Fs} Hz | window {net.W + 1} samples");
        return true;
    }

    bool StartSensors()
    {
        // Cache the JNI field ids once; the callback runs ~800 times per second.
        IntPtr eventClass = AndroidJNI.FindClass("android/hardware/SensorEvent");
        SensorProxy.TimestampField = AndroidJNI.GetFieldID(eventClass, "timestamp", "J");
        SensorProxy.ValuesField = AndroidJNI.GetFieldID(eventClass, "values", "[F");
        AndroidJNI.DeleteLocalRef(eventClass);

        using (var unityPlayer = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
        using (var activity = unityPlayer.GetStatic<AndroidJavaObject>("currentActivity"))
        {
            sensorManager = activity.Call<AndroidJavaObject>("getSystemService", "sensor");
        }

        if (sensorManager == null)
        {
            Fail("SensorManager unavailable");
            return false;
        }

        int[] sensorTypes = { 1, 4 };           // ACCELEROMETER, GYROSCOPE
        string message = "";
        bool allOk = true;

        for (int i = 0; i < 2; i++)
        {
            using (var sensor = sensorManager.Call<AndroidJavaObject>("getDefaultSensor", sensorTypes[i]))
            {
                if (sensor == null)
                {
                    message += (i == 0 ? " accel:n/a" : " gyro:n/a");
                    allOk = false;
                    continue;
                }

                handlerThreads[i] = new AndroidJavaObject("android.os.HandlerThread", "CardboardTapSensor" + i);
                handlerThreads[i].Call("start");
                using (var looper = handlerThreads[i].Call<AndroidJavaObject>("getLooper"))
                    handlers[i] = new AndroidJavaObject("android.os.Handler", looper);

                listeners[i] = new SensorProxy(this, i);
                int periodUs = Math.Max(1000, 1000000 / CardboardTap.SensorRateHz);
                bool registered = sensorManager.Call<bool>(
                    "registerListener", listeners[i], sensor, periodUs, handlers[i]);

                message += (i == 0 ? " accel:" : " gyro:") + (registered ? "ok" : "FAILED");
                allOk &= registered;
            }
        }

        if (!allOk)
        {
            Fail("Sensor error:" + message);
            StopSensors();
            return false;
        }

        CardboardTap.SetStatus(
            $"{modelLabel} | grid {net.Fs} Hz | sensors:{message}");
        return true;
    }

    void StopSensors()
    {
        for (int i = 0; i < 2; i++)
        {
            try
            {
                if (listeners[i] != null && sensorManager != null)
                    sensorManager.Call("unregisterListener", listeners[i]);
            }
            catch (Exception) { }

            try { handlerThreads[i]?.Call<bool>("quitSafely"); }
            catch (Exception) { }

            try { handlers[i]?.Dispose(); } catch (Exception) { }
            try { handlerThreads[i]?.Dispose(); } catch (Exception) { }

            listeners[i] = null;
            handlers[i] = null;
            handlerThreads[i] = null;
        }

        try { sensorManager?.Dispose(); } catch (Exception) { }
        sensorManager = null;
    }

    void Push(int sensorId, long timestampNs, float[] values)
    {
        var buffer = buffers[sensorId];
        lock (sync)
        {
            buffer.Timestamp[buffer.Head] = timestampNs;
            buffer.Values[buffer.Head * Channels] = values[0];
            buffer.Values[buffer.Head * Channels + 1] = values[1];
            buffer.Values[buffer.Head * Channels + 2] = values[2];

            buffer.Head = (buffer.Head + 1) & BufferMask;
            if (buffer.Count < BufferSize) buffer.Count++;
            buffer.Total++;

            version++;
            Monitor.Pulse(sync);
        }
    }

    sealed class SensorProxy : AndroidJavaProxy
    {
        internal static IntPtr TimestampField;
        internal static IntPtr ValuesField;

        readonly CardboardTapRunner runner;
        readonly int sensorId;

        public SensorProxy(CardboardTapRunner runner, int sensorId)
            : base("android.hardware.SensorEventListener")
        {
            this.runner = runner;
            this.sensorId = sensorId;
        }

        // Overriding Invoke skips AndroidJavaProxy's per-call reflection lookup, and raw JNI
        // field reads skip AndroidJavaObject.Get<T>'s name lookups. Both matter at 800 events/s.
        public override AndroidJavaObject Invoke(string methodName, object[] args)
        {
            if (methodName == "onSensorChanged")
            {
                var sensorEvent = (AndroidJavaObject)args[0];
                try
                {
                    IntPtr raw = sensorEvent.GetRawObject();
                    long timestamp = AndroidJNI.GetLongField(raw, TimestampField);
                    IntPtr valuesArray = AndroidJNI.GetObjectField(raw, ValuesField);
                    float[] values = AndroidJNI.FromFloatArray(valuesArray);
                    AndroidJNI.DeleteLocalRef(valuesArray);
                    runner.Push(sensorId, timestamp, values);
                }
                finally
                {
                    sensorEvent.Dispose();
                }
                return null;
            }

            if (methodName == "onAccuracyChanged")
            {
                for (int i = 0; i < args.Length; i++)
                {
                    if (args[i] is AndroidJavaObject obj) obj.Dispose();
                }
                return null;
            }

            return base.Invoke(methodName, args);   // hashCode / equals / toString
        }
    }

    void StartWorker()
    {
        running = true;
        worker = new Thread(Run)
        {
            IsBackground = true,
            Name = "CardboardTap",
            Priority = System.Threading.ThreadPriority.AboveNormal
        };
        worker.Start();
    }

    void Fail(string message)
    {
        CardboardTap.SetStatus(message);
        Debug.LogError("[CardboardTap] " + message);
    }

    // ============================================================ inference worker
    void Run()
    {
        var detector = new PeakDetector();
        var timestamps = new long[BufferSize];
        var values = new float[BufferSize * Channels];

        long seenVersion = -1;
        long seenAccelTotal = 0;
        long t0 = 0, t1 = 0, t2 = 0;
        int history = 0;
        long lastImpactNs = long.MinValue / 4;

        bool pending = false;
        long pendingEndNs = 0;
        long pendingWallMs = 0;

        var clock = Stopwatch.StartNew();
        long lastRateMs = 0;
        long lastAccelTotal = 0;
        long lastGyroTotal = 0;
        float accelHz = 0f;
        float gyroHz = 0f;

        while (running)
        {
            int sampleCount;
            long newestAccel, newestGyro;

            lock (sync)
            {
                if (version == seenVersion && running) Monitor.Wait(sync, 20);
                seenVersion = version;

                var accel = buffers[0];
                sampleCount = (int)Math.Min(accel.Total - seenAccelTotal, BufferSize);
                for (int k = 0; k < sampleCount; k++)
                {
                    int i = (accel.Head - sampleCount + k) & BufferMask;
                    timestamps[k] = accel.Timestamp[i];
                    values[k * Channels] = accel.Values[i * Channels];
                    values[k * Channels + 1] = accel.Values[i * Channels + 1];
                    values[k * Channels + 2] = accel.Values[i * Channels + 2];
                }
                seenAccelTotal = accel.Total;
                newestAccel = accel.Count > 0
                    ? accel.Timestamp[(accel.Head - 1) & BufferMask]
                    : long.MinValue;

                var gyro = buffers[1];
                newestGyro = gyro.Count > 0
                    ? gyro.Timestamp[(gyro.Head - 1) & BufferMask]
                    : long.MinValue;
            }

            if (!CardboardTap.Enabled)
            {
                pending = false;
                continue;
            }

            ConfigureDetector(detector);

            // ---- 1) peak detection on every new accelerometer sample
            for (int k = 0; k < sampleCount; k++)
            {
                long timestamp = timestamps[k];
                t2 = t1;
                t1 = t0;
                t0 = timestamp;
                if (history < 3) history++;

                var point = new SensorDataPoint(
                    timestamp,
                    values[k * Channels],
                    values[k * Channels + 1],
                    values[k * Channels + 2]);

                if (detector.ProcessDataPoint(point) == null) continue;

                // The detector reports an impact a couple of samples late; use the sample
                // two positions back as the impact estimate (matches the previous plugin).
                long impact = history >= 3 ? t2 : timestamp;
                long cooldownNs = (long)(CardboardTap.CooldownSeconds * 1e9);
                bool accepted = !pending && impact - lastImpactNs >= cooldownNs;
                if (!accepted) continue;

                pending = true;
                pendingEndNs = impact + (long)(CardboardTap.PostImpactSeconds * 1e9);
                pendingWallMs = clock.ElapsedMilliseconds;
                lastImpactNs = impact;
            }

            // ---- 2) classify once the window end has arrived in both sensor streams
            if (pending)
            {
                long common = Math.Min(newestAccel, newestGyro);
                if (common >= pendingEndNs)
                {
                    Classify(pendingEndNs);
                    pending = false;
                }
                else if (clock.ElapsedMilliseconds - pendingWallMs > 600)
                {
                    pending = false;   // sensor stream stalled
                }
            }

            long nowMs = clock.ElapsedMilliseconds;
            if (nowMs - lastRateMs >= 1000)
            {
                float dt = (nowMs - lastRateMs) / 1000f;
                lock (sync)
                {
                    accelHz = (buffers[0].Total - lastAccelTotal) / dt;
                    gyroHz = (buffers[1].Total - lastGyroTotal) / dt;
                    lastAccelTotal = buffers[0].Total;
                    lastGyroTotal = buffers[1].Total;
                }
                lastRateMs = nowMs;
                CardboardTap.SetStatus(
                    $"{modelLabel} | accel {accelHz:F0} Hz | gyro {gyroHz:F0} Hz");
            }
        }
    }

    void Classify(long endNs)
    {
        lock (sync)
        {
            Extract(buffers[0], endNs, net.Fs, net.W + 1, window, 0, AccelToG);
            Extract(buffers[1], endNs, net.Fs, net.W + 1, window, 3, 1f);
        }

        float[] probabilities = net.Forward(window);

        int best = 0;
        for (int i = 1; i < probabilities.Length; i++)
            if (probabilities[i] > probabilities[best]) best = i;

        if (best < TapClassFirst || probabilities[best] < CardboardTap.TapThreshold) return;

        events.Enqueue(new TapEvent
        {
            Direction = DirectionForClass(best),
            Confidence = probabilities[best]
        });
    }

    static CardboardTap.Direction DirectionForClass(int classIndex)
    {
        switch (classIndex)
        {
            case 1: return CardboardTap.Direction.Left;
            case 2: return CardboardTap.Direction.Right;
            case 3: return CardboardTap.Direction.Top;
            case 4: return CardboardTap.Direction.Bottom;
            case 5: return CardboardTap.Direction.Front;
            default: return CardboardTap.Direction.Front;
        }
    }

    static void ConfigureDetector(PeakDetector detector)
    {
        detector.Mode = CardboardTap.DetectionMode;
        detector.Threshold = CardboardTap.PeakThreshold;
        detector.FftWindowSeconds = CardboardTap.FftWindowSeconds;
        detector.FftMinSamples = CardboardTap.FftMinSamples;
        detector.FftMaxFrequencyHz = CardboardTap.FftMaxFrequencyHz;
        detector.FftAreaStartHz = CardboardTap.FftAreaStartHz;
        detector.FftTapAreaSumThreshold = CardboardTap.FftTapAreaSumThreshold;
        detector.FftTapAreaRatioThreshold = CardboardTap.FftTapAreaRatioThreshold;
    }

    // Zero-order hold both sensors onto the model grid:
    //   endNs - (N-1-k)/fs, oldest first. Caller holds `sync`.
    static void Extract(SensorBuffer buffer, long endNs, int fs, int count, float[] destination, int offset, float scale)
    {
        int index = (buffer.Head - 1) & BufferMask;
        int position = 0;
        int available = buffer.Count;

        for (int k = count - 1; k >= 0; k--)
        {
            long gridTime = endNs - (long)Math.Round((count - 1 - k) * 1e9 / fs);
            while (position < available - 1 && buffer.Timestamp[index] > gridTime)
            {
                index = (index - 1) & BufferMask;
                position++;
            }

            int destinationIndex = k * Channels + offset;
            int sourceIndex = index * Channels;
            destination[destinationIndex] = buffer.Values[sourceIndex] * scale;
            destination[destinationIndex + 1] = buffer.Values[sourceIndex + 1] * scale;
            destination[destinationIndex + 2] = buffer.Values[sourceIndex + 2] * scale;
        }
    }
#endif
}
