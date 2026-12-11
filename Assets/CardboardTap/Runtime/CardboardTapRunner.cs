// CardboardTapRunner.cs
//
// Hidden runtime object created by CardboardTap. Owns the IMU TapNet thread and the
// Android stereo AudioRecord SlideForest thread. All events are raised on the Unity
// main thread from Update().
using System;
using System.Collections.Concurrent;
using System.Threading;
using UnityEngine;
using Stopwatch = System.Diagnostics.Stopwatch;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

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

    struct SlideEvent
    {
        public CardboardTap.SlideDirection Direction;
        public float SlideConfidence;
        public float DirectionConfidence;
    }

#if UNITY_ANDROID && !UNITY_EDITOR
    static readonly float AccelToG = 1f / 9.80665f;

    readonly object sync = new object();
    readonly SensorBuffer[] buffers = { new SensorBuffer(), new SensorBuffer() };   // 0 = accel, 1 = gyro
    readonly ConcurrentQueue<TapEvent> events = new ConcurrentQueue<TapEvent>();
    readonly ConcurrentQueue<SlideEvent> slideEvents = new ConcurrentQueue<SlideEvent>();
    readonly ConcurrentQueue<Action> mainQueue = new ConcurrentQueue<Action>();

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

    // Stereo audio slide detector state
    SlideForest slideGeneral;
    SlideForest slideDirection;
    Thread slideWorker;
    volatile bool slideRunning;
    AndroidJavaObject audioRec;
    string deviceModelCache;
    int sdkIntCache;
#endif

    void Awake()
    {
        DontDestroyOnLoad(gameObject);
    }

    void Start()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        deviceModelCache = SystemInfo.deviceModel ?? "unknown";
        using (var ver = new AndroidJavaClass("android.os.Build$VERSION"))
            sdkIntCache = ver.GetStatic<int>("SDK_INT");

        if (LoadModel() && StartSensors())
        {
            StartWorker();
            CardboardTap.SetRunning(true);
        }

        InitSlideBackend();
#else
        CardboardTap.SetStatus("Editor keyboard: W/A/S/D/F = tap, R/Left/Right = slide");
        CardboardTap.SetSlideStatus("Editor keyboard: Left = R->L, Right = L->R, R = R->L");
        CardboardTap.SetRunning(true);
#endif
    }

    void Update()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        while (mainQueue.TryDequeue(out var action))
            action();
#endif

        if (!CardboardTap.Enabled)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            while (events.TryDequeue(out _)) { }
            while (slideEvents.TryDequeue(out _)) { }
#endif
            return;
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        while (events.TryDequeue(out TapEvent tap))
            CardboardTap.EmitTap(tap.Direction, tap.Confidence);

        if (!CardboardTap.SlideEnabled)
        {
            while (slideEvents.TryDequeue(out _)) { }
        }
        else
        {
            while (slideEvents.TryDequeue(out SlideEvent slide))
                CardboardTap.EmitSlide(slide.Direction, slide.SlideConfidence, slide.DirectionConfidence);
        }
#else
        ReadKeyboard();
#endif
    }

    void OnDestroy()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        running = false;
        lock (sync) Monitor.PulseAll(sync);
        if (worker != null) { worker.Join(500); worker = null; }
        StopSensors();

        StopSlideBackend();
#endif
        CardboardTap.SetRunning(false);
        CardboardTap.SetStatus("Stopped.");
        CardboardTap.SetSlideStatus("Stopped.");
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
        if (keyboard.rKey.wasPressedThisFrame || keyboard.leftArrowKey.wasPressedThisFrame)
            CardboardTap.EmitSlide(CardboardTap.SlideDirection.RightToLeft, 1f, 1f);
        if (keyboard.rightArrowKey.wasPressedThisFrame)
            CardboardTap.EmitSlide(CardboardTap.SlideDirection.LeftToRight, 1f, 1f);
#elif ENABLE_LEGACY_INPUT_MANAGER
        if (Input.GetKeyDown(KeyCode.W)) Tap(CardboardTap.Direction.Top);
        if (Input.GetKeyDown(KeyCode.S)) Tap(CardboardTap.Direction.Bottom);
        if (Input.GetKeyDown(KeyCode.A)) Tap(CardboardTap.Direction.Left);
        if (Input.GetKeyDown(KeyCode.D)) Tap(CardboardTap.Direction.Right);
        if (Input.GetKeyDown(KeyCode.F)) Tap(CardboardTap.Direction.Front);
        if (Input.GetKeyDown(KeyCode.R) || Input.GetKeyDown(KeyCode.LeftArrow))
            CardboardTap.EmitSlide(CardboardTap.SlideDirection.RightToLeft, 1f, 1f);
        if (Input.GetKeyDown(KeyCode.RightArrow))
            CardboardTap.EmitSlide(CardboardTap.SlideDirection.LeftToRight, 1f, 1f);
#endif
    }

    static void Tap(CardboardTap.Direction direction) => CardboardTap.EmitTap(direction, 1f);

    // ============================================================ Android slide backend
#if UNITY_ANDROID && !UNITY_EDITOR
    void InitSlideBackend()
    {
        string genName = string.IsNullOrEmpty(CardboardTap.SlideGeneralResourceName)
            ? CardboardTap.DefaultSlideGeneralResource : CardboardTap.SlideGeneralResourceName;
        string dirName = string.IsNullOrEmpty(CardboardTap.SlideDirectionResourceName)
            ? CardboardTap.DefaultSlideDirectionResource : CardboardTap.SlideDirectionResourceName;

        var genAsset = Resources.Load<TextAsset>(genName);
        var dirAsset = Resources.Load<TextAsset>(dirName);
        if (genAsset == null || dirAsset == null)
        {
            CardboardTap.SetSlideStatus("Missing slide .bytes in Resources/");
            return;
        }

        try
        {
            slideGeneral = new SlideForest(genAsset.bytes);
            slideDirection = new SlideForest(dirAsset.bytes);
        }
        catch (Exception e)
        {
            CardboardTap.SetSlideStatus("Slide model load failed: " + e.Message);
            Debug.LogError("[CardboardTap] Slide model load failed: " + e);
            return;
        }

        if (Permission.HasUserAuthorizedPermission(Permission.Microphone))
        {
            StartSlideWorker();
            return;
        }

        CardboardTap.SetSlideStatus("Waiting for microphone permission...");
        var cb = new PermissionCallbacks();
        cb.PermissionGranted += _ => mainQueue.Enqueue(StartSlideWorker);
        cb.PermissionDenied += _ => CardboardTap.SetSlideStatus("Microphone permission denied.");
        Permission.RequestUserPermission(Permission.Microphone, cb);
    }

    void StartSlideWorker()
    {
        if (slideRunning || slideGeneral == null || slideDirection == null) return;
        slideRunning = true;
        slideWorker = new Thread(RunSlide)
        {
            IsBackground = true,
            Name = "CardboardSlide",
            Priority = System.Threading.ThreadPriority.AboveNormal
        };
        slideWorker.Start();
    }

    void StopSlideBackend()
    {
        slideRunning = false;
        if (audioRec != null)
        {
            try { audioRec.Call("stop"); } catch (Exception) { }
        }
        if (slideWorker != null)
        {
            slideWorker.Join(600);
            slideWorker = null;
        }
        if (audioRec != null)
        {
            try { audioRec.Call("release"); } catch (Exception) { }
            audioRec.Dispose();
            audioRec = null;
        }
    }

    int ResolveAudioSourceOnThread()
    {
        string key = "cardboard_slide_src_" + deviceModelCache + "_" + sdkIntCache;
        int cached = -1;
        bool hasCached = false;
        var done = new ManualResetEventSlim(false);
        mainQueue.Enqueue(() =>
        {
            if (PlayerPrefs.HasKey(key))
            {
                hasCached = true;
                cached = PlayerPrefs.GetInt(key, 1);
            }
            done.Set();
        });
        done.Wait(1000);
        if (hasCached) return cached;

        // 6 = VOICE_RECOGNITION, 1 = MIC
        double scoreVoice = ProbeStereoHighBand(6);
        double scoreMic = ProbeStereoHighBand(1);
        int chosen = (scoreVoice > scoreMic) ? 6 : 1;

        mainQueue.Enqueue(() =>
        {
            PlayerPrefs.SetInt(key, chosen);
            PlayerPrefs.Save();
        });
        return chosen;
    }

    double ProbeStereoHighBand(int source)
    {
        const int sr = 16000, stereo = 12, pcm16 = 2, stateInit = 1;
        AndroidJavaObject probe = null;
        IntPtr cls = IntPtr.Zero, arr = IntPtr.Zero;
        try
        {
            int minBuf;
            using (var arCls = new AndroidJavaClass("android.media.AudioRecord"))
                minBuf = arCls.CallStatic<int>("getMinBufferSize", sr, stereo, pcm16);
            if (minBuf <= 0) minBuf = sr * 4;
            int buf = Math.Max(minBuf, SlideAudioDSP.ChunkSize * 4 * 4);

            probe = new AndroidJavaObject("android.media.AudioRecord", source, sr, stereo, pcm16, buf);
            if (probe.Call<int>("getState") != stateInit) return -1.0;
            probe.Call("startRecording");

            IntPtr obj = probe.GetRawObject();
            cls = AndroidJNI.GetObjectClass(obj);
            IntPtr mid = AndroidJNI.GetMethodID(cls, "read", "([SII)I");
            int readShorts = buf / 2;
            arr = AndroidJNI.NewShortArray(readShorts);
            var args = new jvalue[3];
            args[0].l = arr; args[1].i = 0; args[2].i = readShorts;

            var cL = new short[SlideAudioDSP.ChunkSize];
            int fill = 0, chunks = 0;
            long total = 0, identical = 0;
            double hiSum = 0.0;

            while (chunks < 6 && slideRunning)
            {
                int n = AndroidJNI.CallIntMethod(obj, mid, args);
                if (n <= 0) break;
                short[] tmp = AndroidJNI.FromShortArray(arr);
                for (int i = 0; i + 1 < n; i += 2)
                {
                    cL[fill++] = tmp[i];
                    if (tmp[i] == tmp[i + 1]) identical++;
                    total++;
                    if (fill == SlideAudioDSP.ChunkSize)
                    {
                        fill = 0;
                        double[] mag = SlideAudioDSP.LeftChunkFftMag(cL);
                        double s = 0.0;
                        for (int k = 96; k < mag.Length; k++) s += mag[k];
                        hiSum += s / (mag.Length - 96);
                        chunks++;
                        if (chunks >= 6) break;
                    }
                }
            }
            if (total == 0 || chunks == 0) return -1.0;
            double identicalPct = 100.0 * identical / total;
            if (identicalPct >= 85.0) return -1.0;
            return hiSum / chunks;
        }
        catch (Exception) { return -1.0; }
        finally
        {
            if (arr != IntPtr.Zero) AndroidJNI.DeleteLocalRef(arr);
            if (cls != IntPtr.Zero) AndroidJNI.DeleteLocalRef(cls);
            if (probe != null)
            {
                try { probe.Call("stop"); } catch (Exception) { }
                try { probe.Call("release"); } catch (Exception) { }
                probe.Dispose();
            }
        }
    }

    void RunSlide()
    {
        const int sr = 16000, stereo = 12, pcm16 = 2, stateInit = 1;
        AndroidJNI.AttachCurrentThread();
        IntPtr cls = IntPtr.Zero, arr = IntPtr.Zero;
        try
        {
            CardboardTap.SetSlideStatus("Probing stereo mic...");
            int source = ResolveAudioSourceOnThread();
            if (!slideRunning) return;

            int minBuf;
            using (var arCls = new AndroidJavaClass("android.media.AudioRecord"))
                minBuf = arCls.CallStatic<int>("getMinBufferSize", sr, stereo, pcm16);
            if (minBuf <= 0) minBuf = sr * 4;
            int bufBytes = Math.Max(minBuf, SlideAudioDSP.ChunkSize * 4 * 4);

            audioRec = new AndroidJavaObject("android.media.AudioRecord", source, sr, stereo, pcm16, bufBytes);
            if (audioRec.Call<int>("getState") != stateInit)
            {
                CardboardTap.SetSlideStatus("AudioRecord init failed.");
                return;
            }
            audioRec.Call("startRecording");

            string srcLabel = source == 6 ? "VOICE_REC" : "MIC";
            CardboardTap.SetSlideStatus($"Slide ready ({srcLabel}, {slideDirection.FeatureSetName})");

            IntPtr obj = audioRec.GetRawObject();
            cls = AndroidJNI.GetObjectClass(obj);
            IntPtr mid = AndroidJNI.GetMethodID(cls, "read", "([SII)I");
            int readShorts = bufBytes / 2;
            arr = AndroidJNI.NewShortArray(readShorts);
            var args = new jvalue[3];
            args[0].l = arr; args[1].i = 0; args[2].i = readShorts;

            int pcmChunks = slideDirection.NChunks > 0 ? slideDirection.NChunks : SlideAudioDSP.PcmChunks;
            int slideClassIdx = slideGeneral.IndexOfClass(1);
            var ringL = new short[pcmChunks][];
            var ringR = new short[pcmChunks][];
            for (int c = 0; c < pcmChunks; c++)
            {
                ringL[c] = new short[SlideAudioDSP.ChunkSize];
                ringR[c] = new short[SlideAudioDSP.ChunkSize];
            }

            var chunkL = new short[SlideAudioDSP.ChunkSize];
            var chunkR = new short[SlideAudioDSP.ChunkSize];
            var snapL = new short[pcmChunks * SlideAudioDSP.ChunkSize];
            var snapR = new short[pcmChunks * SlideAudioDSP.ChunkSize];

            var featL = new double[slideGeneral.NFeatures];
            var featR = new double[slideGeneral.NFeatures];
            var genProbsL = new double[slideGeneral.Classes.Length];
            var genProbsR = new double[slideGeneral.Classes.Length];

            var dirFeat = new double[slideDirection.NFeatures];
            var dirProbs = new double[slideDirection.Classes.Length];

            int fill = 0, ringHead = 0, ringCount = 0, cooldown = 0, chunkCounter = 0;
            float lastPL = 0f, lastPR = 0f;

            while (slideRunning)
            {
                int n = AndroidJNI.CallIntMethod(obj, mid, args);
                if (n <= 0)
                {
                    if (n < 0) break;
                    continue;
                }
                short[] tmp = AndroidJNI.FromShortArray(arr);

                for (int i = 0; i + 1 < n; i += 2)
                {
                    chunkL[fill] = tmp[i];
                    chunkR[fill] = tmp[i + 1];
                    fill++;

                    if (fill == SlideAudioDSP.ChunkSize)
                    {
                        fill = 0;
                        chunkCounter++;

                        Buffer.BlockCopy(chunkL, 0, ringL[ringHead], 0, SlideAudioDSP.ChunkSize * 2);
                        Buffer.BlockCopy(chunkR, 0, ringR[ringHead], 0, SlideAudioDSP.ChunkSize * 2);
                        ringHead = (ringHead + 1) % pcmChunks;
                        if (ringCount < pcmChunks) ringCount++;

                        if (cooldown > 0)
                        {
                            cooldown--;
                            continue;
                        }

                        if (!CardboardTap.Enabled || !CardboardTap.SlideEnabled) continue;

                        if (ringCount == pcmChunks)
                        {
                            for (int c = 0; c < pcmChunks; c++)
                            {
                                int srcIdx = (ringHead + c) % pcmChunks;
                                int dstOff = c * SlideAudioDSP.ChunkSize * 2;
                                Buffer.BlockCopy(ringL[srcIdx], 0, snapL, dstOff, SlideAudioDSP.ChunkSize * 2);
                                Buffer.BlockCopy(ringR[srcIdx], 0, snapR, dstOff, SlideAudioDSP.ChunkSize * 2);
                            }

                            SlideAudioDSP.ExtractPcmGeneralFeatures(snapL, featL);
                            SlideAudioDSP.ExtractPcmGeneralFeatures(snapR, featR);
                            slideGeneral.PredictProba(featL, genProbsL);
                            slideGeneral.PredictProba(featR, genProbsR);

                            lastPL = (float)genProbsL[slideClassIdx];
                            lastPR = (float)genProbsR[slideClassIdx];
                            float pSlide = Math.Max(lastPL, lastPR);

                            if (pSlide > CardboardTap.SlideThreshold)
                            {
                                cooldown = Math.Max(pcmChunks, (int)Math.Round(CardboardTap.SlideCooldownSeconds / (1024.0 / 16000.0)));

                                SlideAudioDSP.ExtractDirectionFeatures(snapL, snapR, slideDirection.FeatureSetCode, dirFeat);
                                slideDirection.PredictProba(dirFeat, dirProbs);

                                int best = 0;
                                for (int c = 1; c < dirProbs.Length; c++)
                                    if (dirProbs[c] > dirProbs[best]) best = c;

                                int dirClass = slideDirection.Classes[best];
                                float dConf = (float)dirProbs[best];

                                CardboardTap.SlideDirection dir;
                                if (dConf >= CardboardTap.SlideDirectionThreshold)
                                {
                                    bool isRL = dirClass == 1;
                                    if (CardboardTap.InvertSlideDirection) isRL = !isRL;
                                    dir = isRL ? CardboardTap.SlideDirection.RightToLeft : CardboardTap.SlideDirection.LeftToRight;
                                }
                                else
                                {
                                    dir = CardboardTap.SlideDirection.Unsure;
                                }

                                slideEvents.Enqueue(new SlideEvent
                                {
                                    Direction = dir,
                                    SlideConfidence = pSlide,
                                    DirectionConfidence = dConf
                                });
                            }
                        }

                        if (chunkCounter % 16 == 0)
                        {
                            CardboardTap.SetSlideStatus(
                                $"slide {srcLabel} | L:{lastPL:P0} R:{lastPR:P0} | dir {slideDirection.FeatureSetName}");
                        }
                    }
                }
            }
        }
        catch (Exception e)
        {
            CardboardTap.SetSlideStatus("Slide error: " + e.Message);
            Debug.LogError("[CardboardTap] Slide worker error: " + e);
        }
        finally
        {
            if (arr != IntPtr.Zero) AndroidJNI.DeleteLocalRef(arr);
            if (cls != IntPtr.Zero) AndroidJNI.DeleteLocalRef(cls);
            AndroidJNI.DetachCurrentThread();
        }
    }

    // ============================================================ Android IMU sensors (unchanged)
    bool LoadModel()
    {
        string resourceName = CardboardTap.ModelResourceName;
        if (string.IsNullOrEmpty(resourceName)) resourceName = CardboardTap.DefaultModelResource;

        var asset = Resources.Load<TextAsset>(resourceName);
        if (asset == null) { Fail("Missing model: Resources/" + resourceName + ".bytes"); return false; }

        try
        {
            net = new TapNet(asset.bytes);
            if (net.NCls != 6) throw new Exception("expected 6 classes, found " + net.NCls);
            window = new float[(net.W + 1) * Channels];
        }
        catch (Exception exception) { Fail("Model load failed: " + exception.Message); return false; }

        modelLabel = resourceName;
        CardboardTap.SetStatus($"{modelLabel} | grid {net.Fs} Hz | window {net.W + 1} samples");
        return true;
    }

    bool StartSensors()
    {
        IntPtr eventClass = AndroidJNI.FindClass("android/hardware/SensorEvent");
        SensorProxy.TimestampField = AndroidJNI.GetFieldID(eventClass, "timestamp", "J");
        SensorProxy.ValuesField = AndroidJNI.GetFieldID(eventClass, "values", "[F");
        AndroidJNI.DeleteLocalRef(eventClass);

        using (var unityPlayer = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
        using (var activity = unityPlayer.GetStatic<AndroidJavaObject>("currentActivity"))
            sensorManager = activity.Call<AndroidJavaObject>("getSystemService", "sensor");

        if (sensorManager == null) { Fail("SensorManager unavailable"); return false; }

        int[] sensorTypes = { 1, 4 };
        string message = "";
        bool allOk = true;

        for (int i = 0; i < 2; i++)
        {
            using (var sensor = sensorManager.Call<AndroidJavaObject>("getDefaultSensor", sensorTypes[i]))
            {
                if (sensor == null) { message += (i == 0 ? " accel:n/a" : " gyro:n/a"); allOk = false; continue; }

                handlerThreads[i] = new AndroidJavaObject("android.os.HandlerThread", "CardboardTapSensor" + i);
                handlerThreads[i].Call("start");
                using (var looper = handlerThreads[i].Call<AndroidJavaObject>("getLooper"))
                    handlers[i] = new AndroidJavaObject("android.os.Handler", looper);

                listeners[i] = new SensorProxy(this, i);
                int periodUs = Math.Max(1000, 1000000 / CardboardTap.SensorRateHz);
                bool registered = sensorManager.Call<bool>("registerListener", listeners[i], sensor, periodUs, handlers[i]);
                message += (i == 0 ? " accel:" : " gyro:") + (registered ? "ok" : "FAILED");
                allOk &= registered;
            }
        }

        if (!allOk) { Fail("Sensor error:" + message); StopSensors(); return false; }

        CardboardTap.SetStatus($"{modelLabel} | grid {net.Fs} Hz | sensors:{message}");
        return true;
    }

    void StopSensors()
    {
        for (int i = 0; i < 2; i++)
        {
            try { if (listeners[i] != null && sensorManager != null) sensorManager.Call("unregisterListener", listeners[i]); }
            catch (Exception) { }
            try { handlerThreads[i]?.Call<bool>("quitSafely"); } catch (Exception) { }
            try { handlers[i]?.Dispose(); } catch (Exception) { }
            try { handlerThreads[i]?.Dispose(); } catch (Exception) { }
            listeners[i] = null; handlers[i] = null; handlerThreads[i] = null;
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

        public SensorProxy(CardboardTapRunner runner, int sensorId) : base("android.hardware.SensorEventListener")
        {
            this.runner = runner; this.sensorId = sensorId;
        }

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
                finally { sensorEvent.Dispose(); }
                return null;
            }
            if (methodName == "onAccuracyChanged")
            {
                for (int i = 0; i < args.Length; i++) if (args[i] is AndroidJavaObject obj) obj.Dispose();
                return null;
            }
            return base.Invoke(methodName, args);
        }
    }

    void StartWorker()
    {
        running = true;
        worker = new Thread(Run) { IsBackground = true, Name = "CardboardTap", Priority = System.Threading.ThreadPriority.AboveNormal };
        worker.Start();
    }

    void Fail(string message)
    {
        CardboardTap.SetStatus(message);
        Debug.LogError("[CardboardTap] " + message);
    }

    void Run()
    {
        var detector = new PeakDetector();
        var timestamps = new long[BufferSize];
        var values = new float[BufferSize * Channels];

        long seenVersion = -1, seenAccelTotal = 0, t0 = 0, t1 = 0, t2 = 0;
        int history = 0;
        long lastImpactNs = long.MinValue / 4;
        bool pending = false;
        long pendingEndNs = 0, pendingWallMs = 0;

        var clock = Stopwatch.StartNew();
        long lastRateMs = 0, lastAccelTotal = 0, lastGyroTotal = 0;
        float accelHz = 0f, gyroHz = 0f;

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
                newestAccel = accel.Count > 0 ? accel.Timestamp[(accel.Head - 1) & BufferMask] : long.MinValue;
                var gyro = buffers[1];
                newestGyro = gyro.Count > 0 ? gyro.Timestamp[(gyro.Head - 1) & BufferMask] : long.MinValue;
            }

            if (!CardboardTap.Enabled) { pending = false; continue; }
            ConfigureDetector(detector);

            for (int k = 0; k < sampleCount; k++)
            {
                long timestamp = timestamps[k];
                t2 = t1; t1 = t0; t0 = timestamp;
                if (history < 3) history++;

                var point = new SensorDataPoint(timestamp, values[k * Channels], values[k * Channels + 1], values[k * Channels + 2]);
                if (detector.ProcessDataPoint(point) == null) continue;

                long impact = history >= 3 ? t2 : timestamp;
                long cooldownNs = (long)(CardboardTap.CooldownSeconds * 1e9);
                if (!pending && impact - lastImpactNs >= cooldownNs)
                {
                    pending = true;
                    pendingEndNs = impact + (long)(CardboardTap.PostImpactSeconds * 1e9);
                    pendingWallMs = clock.ElapsedMilliseconds;
                    lastImpactNs = impact;
                }
            }

            if (pending)
            {
                long common = Math.Min(newestAccel, newestGyro);
                if (common >= pendingEndNs) { Classify(pendingEndNs); pending = false; }
                else if (clock.ElapsedMilliseconds - pendingWallMs > 600) pending = false;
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
                CardboardTap.SetStatus($"{modelLabel} | accel {accelHz:F0} Hz | gyro {gyroHz:F0} Hz");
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

        events.Enqueue(new TapEvent { Direction = DirectionForClass(best), Confidence = probabilities[best] });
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
