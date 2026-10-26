// SensorAudioLogger.cs  (tap data collection version)
// -----------------------------------------------------------------------------
// Collects raw Accelerometer, Gyroscope, Magnetometer (CSV) and STEREO microphone
// (WAV) data on Android, at the highest rate the hardware allows, for building a
// phone-tap detection algorithm.
// NO detection is done here - it only dumps raw data.
//
// FLOW
//   1. User types the side (e.g. "right", "left", "top", "back") and presses START once.
//   2. Screen shows a big countdown:  3 ... 2 ... 1 ... TAP
//   3. The user taps the phone when TAP appears.
//   4. Recording continues for a few seconds after TAP (editable), then that take is
//      saved automatically as   tap_<side>_<n>.csv  (+ tap_<side>_<n>.wav)
//      e.g. tap_right_1.csv / tap_right_1.wav, tap_right_2.csv ...
//      (n = first free number for that side).
//   5. The next take starts immediately (3, 2, 1, TAP, 3, 2, 1, TAP ...) and keeps
//      looping, one file per take, until STOP is pressed.
//      STOP while TAP is showing saves the current take; STOP during the
//      countdown discards the unfinished take.
//
// SETUP
// 1. Drop this script on any GameObject in an empty scene (UI is drawn with OnGUI,
//    no Canvas needed).
// 2. Player Settings > Publishing Settings > enable "Custom Main Manifest" and add:
//
//    <uses-permission android:name="android.permission.RECORD_AUDIO"/>
//    <uses-permission android:name="android.permission.HIGH_SAMPLING_RATE_SENSORS"/>  <!-- >200 Hz on Android 12+ -->
//    <uses-permission android:name="android.permission.WRITE_EXTERNAL_STORAGE" android:maxSdkVersion="29"/>
//    <uses-permission android:name="android.permission.MANAGE_EXTERNAL_STORAGE"/>     <!-- only for public folders on Android 11+ -->
//    ...and on the <application> tag: android:requestLegacyExternalStorage="true"
//
// 3. Build for Android (IL2CPP or Mono, any API level >= 24 recommended).
//
// STORAGE / PERMISSION LOGIC
//  - Default folder = app-specific external storage
//      /storage/emulated/0/Android/data/<package>/files/SensorLogs
//    -> needs NO permission on any Android version.
//  - Any other folder (e.g. /storage/emulated/0/Documents/SensorLogger):
//      Android 11+ : app opens the "All files access" settings page (MANAGE_EXTERNAL_STORAGE)
//      Android 10- : normal runtime WRITE_EXTERNAL_STORAGE request
//
// CSV FORMAT (long format, one row per sample, all sensors share one clock)
//   t_ns,sensor,x,y,z
//   t_ns   = SensorEvent.timestamp (ns, SystemClock.elapsedRealtimeNanos timebase)
//   accel  = m/s^2, gyro = rad/s, mag = microtesla
//   marker rows (same clock) tell you where the countdown was; x = value shown:
//        x=3, 2, 1  -> countdown numbers appeared
//        x=0        -> "TAP" appeared on screen
//        x=-1       -> recording ended
//   The physical tap happens somewhere after the x=0 marker (reaction time).
//   A row "audio_start" gives the same-clock time when the WAV recording started
//   (x = audio sample rate, y = channels) so audio and sensors can be aligned.
// -----------------------------------------------------------------------------

using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.Android;

public class SensorAudioLogger : MonoBehaviour
{
    // ------------------------------------------------------------ editable settings
    string side = "right";                        // typed by the user -> tap_<side>_<n>.csv
    string folder = "";
    string postTapText = "2";                     // seconds to keep recording after TAP appears
    string[] hzText = { "max", "max", "max" };    // accel, gyro, mag  ("max" or a number in Hz)
    bool[] useSensor = { true, true, true };
    bool uncalibrated = false;                    // raw sensor variants (no bias/hard-iron compensation)
    bool useAudio = true;
    string audioRateText = "max";                 // "max" tries 192k > 96k > 48k > 44.1k
    string audioGainText = "1";                   // digital gain applied to the WAV
    bool unprocessedMic = true;                   // UNPROCESSED source: no AGC / noise suppression

    // ------------------------------------------------------------ constants
    static readonly string[] Names = { "accel", "gyro", "mag", "marker", "audio_start" };
    static readonly string[] Labels = { "accel", "gyro", "mag" };
    static readonly int[] TypeCal = { 1, 4, 2 };      // ACCELEROMETER, GYROSCOPE, MAGNETIC_FIELD
    static readonly int[] TypeUncal = { 35, 16, 14 }; // *_UNCALIBRATED
    static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    const float CountdownSeconds = 3f;                // 3, 2, 1 (1 s each) then TAP

    // ------------------------------------------------------------ runtime state
    struct Sample { public byte id; public long t; public float x, y, z; }

    readonly ConcurrentQueue<Sample> queue = new ConcurrentQueue<Sample>();
    readonly ConcurrentQueue<Action> mainQueue = new ConcurrentQueue<Action>();
    readonly int[] counts = new int[4];
    readonly float[] lastVals = new float[9];
    readonly string[] sensorInfo = { "", "", "" };

    AndroidJavaObject activity, sensorManager;
    AndroidJavaObject[] handlerThreads = new AndroidJavaObject[3];
    AndroidJavaObject[] handlers = new AndroidJavaObject[3];
    SensorProxy[] listeners = new SensorProxy[3];

    AndroidJavaObject audioRec;
    int audioSr, audioSrc;
    volatile bool audioRunning, writerRunning;
    volatile string writerError, audioError;
    long audioBytes;
    Thread audioThread, writerThread;
    float audioGain = 1f;

    string csvPath, wavPath;
    bool recording;
    bool looping;                                 // keep starting new takes until STOP
    string loopDir;
    int savedCount;
    float runStartT, postTapSec = 2f;
    int stage = -1;                               // 0,1,2 = "3","2","1";  3 = "TAP"
    string status = "Idle";
    string lastSaved = "";
    Vector2 scroll;

    // ============================================================ lifecycle
    void Start()
    {
        if (Application.platform != RuntimePlatform.Android)
        {
            status = "Run this on an Android device.";
            return;
        }
        activity = new AndroidJavaClass("com.unity3d.player.UnityPlayer").GetStatic<AndroidJavaObject>("currentActivity");
        folder = AppFolder();
        sensorManager = activity.Call<AndroidJavaObject>("getSystemService", "sensor");
        for (int i = 0; i < 3; i++)
        {
            using (var s = GetSensor(i))
            {
                if (s == null) { sensorInfo[i] = "not available"; continue; }
                int minUs = s.Call<int>("getMinDelay");
                sensorInfo[i] = s.Call<string>("getName") + (minUs > 0 ? $"  (max ≈ {1e6 / minUs:F0} Hz)" : "");
            }
        }
    }

    void Update()
    {
        while (mainQueue.TryDequeue(out var a)) a();

        if (!recording) return;

        float el = Time.unscaledTime - runStartT;
        int st = el < CountdownSeconds ? (int)el : 3;
        if (st != stage)
        {
            stage = st;
            Mark(st < 3 ? 3 - st : 0);           // 3,2,1 -> value; TAP -> 0
        }

        if (el >= CountdownSeconds + postTapSec) FinishRecording();

        if (writerError != null) { status = writerError; writerError = null; }
        if (audioError != null) { status = "Audio error: " + audioError; audioError = null; }
    }

    void OnDestroy() { if (recording) StopRecording(); }

    // ============================================================ UI
    void OnGUI()
    {
        float s = Mathf.Max(1f, Screen.dpi / 160f);
        GUI.matrix = Matrix4x4.Scale(new Vector3(s, s, 1));
        float w = Screen.width / s, h = Screen.height / s;
        var sk = GUI.skin;
        sk.label.fontSize = sk.textField.fontSize = sk.button.fontSize = sk.toggle.fontSize = 15;
        sk.label.wordWrap = true;

        if (recording) { DrawCountdown(w, h); return; }

        GUILayout.BeginArea(new Rect(10, 10, w - 20, h - 20));
        scroll = GUILayout.BeginScrollView(scroll);

        GUILayout.Label("Tap data collection");
        Field("Side", ref side);
        GUILayout.Label("Saved as tap_" + SideTag() + "_<n>.csv   (next: " + NextFileName() + ".csv)");
        Field("Rec. after TAP (s)", ref postTapText);

        GUILayout.Space(8);
        Field("Folder", ref folder);
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("App folder (no permission)", GUILayout.Height(34))) folder = AppFolder();
        if (GUILayout.Button("Documents/SensorLogger", GUILayout.Height(34))) folder = PublicDocsFolder();
        GUILayout.EndHorizontal();

        GUILayout.Space(8);
        GUILayout.Label("Sensors  (Hz: number or 'max')");
        for (int i = 0; i < 3; i++)
        {
            GUILayout.BeginHorizontal();
            useSensor[i] = GUILayout.Toggle(useSensor[i], Labels[i], GUILayout.Width(90));
            hzText[i] = GUILayout.TextField(hzText[i], GUILayout.MinWidth(80));
            GUILayout.EndHorizontal();
            GUILayout.Label("   " + sensorInfo[i]);
        }
        uncalibrated = GUILayout.Toggle(uncalibrated, "Raw / uncalibrated sensor variants");

        GUILayout.Space(8);
        useAudio = GUILayout.Toggle(useAudio, "Record stereo microphone (WAV, 16-bit)");
        Field("Audio Hz", ref audioRateText);
        Field("Audio gain", ref audioGainText);
        unprocessedMic = GUILayout.Toggle(unprocessedMic, "Unprocessed mic source (no AGC/noise suppression)");

        GUILayout.Space(10);
        if (GUILayout.Button("START (loops until STOP)", GUILayout.Height(70))) OnStartPressed();

        GUILayout.Space(6);
        GUILayout.Label(status);
        if (lastSaved.Length > 0) GUILayout.Label("Last saved: " + lastSaved);

        GUILayout.EndScrollView();
        GUILayout.EndArea();
    }

    void DrawCountdown(float w, float h)
    {
        bool tap = stage >= 3;

        // background: dark during countdown, green on TAP
        var prev = GUI.color;
        GUI.color = tap ? new Color(0.1f, 0.6f, 0.2f) : new Color(0.1f, 0.1f, 0.12f);
        GUI.DrawTexture(new Rect(0, 0, w, h), Texture2D.whiteTexture);
        GUI.color = prev;

        var big = new GUIStyle(GUI.skin.label)
        {
            alignment = TextAnchor.MiddleCenter,
            fontStyle = FontStyle.Bold,
            fontSize = (int)Mathf.Min(h * 0.30f, w * 0.30f),
            wordWrap = false
        };
        big.normal.textColor = Color.white;

        string text = stage < 0 ? "" : (tap ? "TAP" : (3 - stage).ToString());
        GUI.Label(new Rect(0, h * 0.15f, w, h * 0.5f), text, big);

        var small = new GUIStyle(GUI.skin.label) { alignment = TextAnchor.MiddleCenter, wordWrap = true };
        small.normal.textColor = Color.white;
        GUI.Label(new Rect(10, h * 0.68f, w - 20, 60),
            "Side: " + SideTag() + "   |   saved this session: " + savedCount +
            (tap ? "\nrecording..." : "\nget ready"), small);

        if (GUI.Button(new Rect(w * 0.2f, h - 80, w * 0.6f, 60), "STOP")) StopLoop();
    }

    static void Field(string label, ref string value)
    {
        GUILayout.BeginHorizontal();
        GUILayout.Label(label, GUILayout.Width(130));
        value = GUILayout.TextField(value, GUILayout.MinWidth(120));
        GUILayout.EndHorizontal();
    }

    // ============================================================ start / permissions
    void OnStartPressed()
    {
        if (Application.platform != RuntimePlatform.Android) { status = "Android device only."; return; }

        string dir = (folder ?? "").Trim();
        if (dir.Length == 0) dir = AppFolder();

        if (!EnsureStorageAccess(dir)) return;
        Action go = () =>
        {
            loopDir = dir;
            savedCount = 0;
            looping = true;
            BeginRecording(dir);
            if (!recording) looping = false;      // failed to start (status explains why)
        };

        if (useAudio) EnsurePermission(Permission.Microphone, go, "Microphone permission denied.");
        else go();
    }

    bool EnsureStorageAccess(string dir)
    {
        // App-specific external dir: never needs a permission.
        if (dir.Contains("/Android/data/" + Application.identifier)) return true;

        int sdk;
        using (var v = new AndroidJavaClass("android.os.Build$VERSION")) sdk = v.GetStatic<int>("SDK_INT");

        if (sdk >= 30)
        {
            using (var env = new AndroidJavaClass("android.os.Environment"))
                if (env.CallStatic<bool>("isExternalStorageManager")) return true;

            try
            {
                using (var uri = new AndroidJavaClass("android.net.Uri").CallStatic<AndroidJavaObject>("parse", "package:" + Application.identifier))
                using (var intent = new AndroidJavaObject("android.content.Intent", "android.settings.MANAGE_APP_ALL_FILES_ACCESS_PERMISSION", uri))
                    activity.Call("startActivity", intent);
                status = "Enable 'All files access' for this app, come back and press START again.";
            }
            catch (Exception e) { status = "Cannot open settings: " + e.Message; }
            return false;
        }

        if (Permission.HasUserAuthorizedPermission(Permission.ExternalStorageWrite)) return true;
        EnsurePermission(Permission.ExternalStorageWrite,
            () => status = "Storage permission granted - press START again.",
            "Storage permission denied.");
        return false;
    }

    void EnsurePermission(string perm, Action onGranted, string deniedMsg)
    {
        if (Permission.HasUserAuthorizedPermission(perm)) { onGranted(); return; }
        var cb = new PermissionCallbacks();
        cb.PermissionGranted += _ => mainQueue.Enqueue(onGranted);
        cb.PermissionDenied += _ => status = deniedMsg;
        cb.PermissionDeniedAndDontAskAgain += _ => status = deniedMsg + " Enable it in the app's system settings.";
        Permission.RequestUserPermission(perm, cb);
    }

    // ============================================================ recording
    void BeginRecording(string dir)
    {
        try { Directory.CreateDirectory(dir); }
        catch (Exception e) { status = "Cannot create folder: " + e.Message; return; }

        string baseName = NextFileName(dir);
        csvPath = Path.Combine(dir, baseName + ".csv");
        wavPath = Path.Combine(dir, baseName + ".wav");

        // audio device first (may fail)
        audioRec = null;
        if (useAudio)
        {
            audioRec = CreateAudioRecord(out audioSr, out audioSrc);
            if (audioRec == null) { status = "Could not open stereo microphone (AudioRecord init failed)."; return; }
        }
        if (!float.TryParse(audioGainText, NumberStyles.Float, Inv, out audioGain) || audioGain <= 0) audioGain = 1f;
        audioBytes = 0; audioError = null;

        if (!float.TryParse(postTapText, NumberStyles.Float, Inv, out postTapSec) || postTapSec < 0.5f)
            postTapSec = 2f;

        for (int i = 0; i < 4; i++) counts[i] = 0;
        while (queue.TryDequeue(out _)) { }
        writerError = null;

        // CSV writer thread
        writerRunning = true;
        writerThread = new Thread(WriterLoop) { IsBackground = true, Priority = System.Threading.ThreadPriority.AboveNormal };
        writerThread.Start();

        // audio
        if (useAudio)
        {
            audioRec.Call("startRecording");
            long t0 = SystemClockNs();
            queue.Enqueue(new Sample { id = 4, t = t0, x = audioSr, y = 2, z = 0 });
            audioRunning = true;
            audioThread = new Thread(AudioLoop) { IsBackground = true, Priority = System.Threading.ThreadPriority.Highest };
            audioThread.Start();
        }

        // sensors
        string sensorMsg = "";
        for (int i = 0; i < 3; i++)
        {
            if (!useSensor[i]) continue;
            using (var sensor = GetSensor(i))
            {
                if (sensor == null) { sensorMsg += $" {Names[i]}:n/a"; continue; }
                int minUs = sensor.Call<int>("getMinDelay");
                int period = ParsePeriodUs(hzText[i], minUs);

                handlerThreads[i] = new AndroidJavaObject("android.os.HandlerThread", "SensorLogger_" + Names[i]);
                handlerThreads[i].Call("start");
                using (var looper = handlerThreads[i].Call<AndroidJavaObject>("getLooper"))
                    handlers[i] = new AndroidJavaObject("android.os.Handler", looper);

                listeners[i] = new SensorProxy(this, i);
                bool ok = sensorManager.Call<bool>("registerListener", listeners[i], sensor, period, handlers[i]);
                sensorMsg += $" {Names[i]}:{(ok ? "ok" : "FAILED")}";
            }
        }

        Screen.sleepTimeout = SleepTimeout.NeverSleep;
        runStartT = Time.unscaledTime;
        stage = -1;                               // Update() writes the first marker ("3")
        recording = true;
        SetImmersive(true);
        status = "Recording -> " + csvPath +
                 (useAudio ? $"\naudio {audioSr} Hz stereo, source {audioSrc}" : "") + "\nsensors:" + sensorMsg;
    }

    // Normal end: stop, write end marker, save.
    void FinishRecording()
    {
        Mark(-1);
        StopRecording();
        lastSaved = csvPath;
        savedCount++;
        status = "Saved:\n" + csvPath + (useAudio ? "\n" + wavPath : "");

        if (looping)
        {
            string saved = status;
            BeginRecording(loopDir);              // next take, no button press needed
            if (recording) status = saved; else looping = false;
        }
    }

    // STOP button: ends the loop. A take already past TAP is saved, an unfinished one is discarded.
    void StopLoop()
    {
        looping = false;
        if (stage >= 3) { FinishRecording(); return; }
        StopRecording();
        try { if (File.Exists(csvPath)) File.Delete(csvPath); } catch { }
        try { if (File.Exists(wavPath)) File.Delete(wavPath); } catch { }
        status = "Stopped. " + savedCount + " take(s) saved. Unfinished take discarded.";
    }

    void StopRecording()
    {
        recording = false;

        for (int i = 0; i < 3; i++)
        {
            try { if (listeners[i] != null) sensorManager.Call("unregisterListener", listeners[i]); } catch { }
            try { handlerThreads[i]?.Call<bool>("quitSafely"); } catch { }
            handlers[i]?.Dispose(); handlers[i] = null;
            handlerThreads[i]?.Dispose(); handlerThreads[i] = null;
            listeners[i] = null;
        }

        audioRunning = false;
        if (audioThread != null) { audioThread.Join(3000); audioThread = null; }
        if (audioRec != null)
        {
            try { audioRec.Call("stop"); audioRec.Call("release"); } catch { }
            audioRec.Dispose(); audioRec = null;
        }

        writerRunning = false;
        if (writerThread != null) { writerThread.Join(5000); writerThread = null; }

        Screen.sleepTimeout = SleepTimeout.SystemSetting;
        SetImmersive(false);
        stage = -1;
    }

    // ============================================================ fullscreen
    int savedUiFlags;

    // Hides status bar + navigation bar and draws under the camera notch while the countdown runs.
    void SetImmersive(bool on)
    {
        if (Application.platform != RuntimePlatform.Android || activity == null) return;
        try { Screen.fullScreen = on; } catch { }
        activity.Call("runOnUiThread", new AndroidJavaRunnable(() =>
        {
            try
            {
                using (var window = activity.Call<AndroidJavaObject>("getWindow"))
                using (var decor = window.Call<AndroidJavaObject>("getDecorView"))
                {
                    if (on)
                    {
                        savedUiFlags = decor.Call<int>("getSystemUiVisibility");
                        // LAYOUT_STABLE | LAYOUT_HIDE_NAVIGATION | LAYOUT_FULLSCREEN | HIDE_NAVIGATION | FULLSCREEN | IMMERSIVE_STICKY
                        decor.Call("setSystemUiVisibility", 0x1706);
                        try
                        {
                            using (var lp = window.Call<AndroidJavaObject>("getAttributes"))
                            {
                                lp.Set<int>("layoutInDisplayCutoutMode", 1);   // SHORT_EDGES (API 28+)
                                window.Call("setAttributes", lp);
                            }
                        }
                        catch (Exception) { }
                    }
                    else decor.Call("setSystemUiVisibility", savedUiFlags);
                }
            }
            catch (Exception) { }
        }));
    }

    // ============================================================ sensors
    class SensorProxy : AndroidJavaProxy
    {
        readonly SensorAudioLogger owner;
        readonly int id;
        public SensorProxy(SensorAudioLogger o, int id) : base("android.hardware.SensorEventListener")
        { owner = o; this.id = id; }

        // Called on the sensor's HandlerThread. Must copy data: SensorEvent objects are recycled.
        public void onSensorChanged(AndroidJavaObject ev)
        {
            try
            {
                long t = ev.Get<long>("timestamp");
                float[] v = ev.Get<float[]>("values");
                owner.Push(id, t, v);
            }
            finally { ev.Dispose(); }
        }

        public void onAccuracyChanged(AndroidJavaObject sensor, int accuracy) { sensor.Dispose(); }
    }

    void Push(int id, long t, float[] v)
    {
        var s = new Sample { id = (byte)id, t = t, x = v[0], y = v.Length > 1 ? v[1] : 0f, z = v.Length > 2 ? v[2] : 0f };
        queue.Enqueue(s);
        Interlocked.Increment(ref counts[id]);
        lastVals[id * 3] = s.x; lastVals[id * 3 + 1] = s.y; lastVals[id * 3 + 2] = s.z;
    }

    // marker row on the same clock as the sensors
    void Mark(float value)
    {
        queue.Enqueue(new Sample { id = 3, t = SystemClockNs(), x = value, y = 0, z = 0 });
    }

    AndroidJavaObject GetSensor(int i)
    {
        AndroidJavaObject s = null;
        if (uncalibrated) s = sensorManager.Call<AndroidJavaObject>("getDefaultSensor", TypeUncal[i]);
        if (s == null) s = sensorManager.Call<AndroidJavaObject>("getDefaultSensor", TypeCal[i]);
        return s;
    }

    // 0 = SENSOR_DELAY_FASTEST (highest rate the sensor can deliver)
    static int ParsePeriodUs(string text, int minDelayUs)
    {
        text = (text ?? "").Trim().ToLowerInvariant();
        if (text.Length == 0 || text == "max" || !double.TryParse(text, NumberStyles.Float, Inv, out double hz) || hz <= 0)
            return 0;
        int us = (int)(1e6 / hz);
        return Mathf.Max(us, minDelayUs);
    }

    // ============================================================ CSV writer
    void WriterLoop()
    {
        try
        {
            var sb = new StringBuilder(1 << 16);
            using (var fs = new FileStream(csvPath, FileMode.Create, FileAccess.Write, FileShare.Read))
            using (var sw = new StreamWriter(fs, new UTF8Encoding(false), 1 << 16))
            {
                sw.Write("t_ns,sensor,x,y,z\n");
                while (true)
                {
                    bool any = false;
                    sb.Length = 0;
                    while (queue.TryDequeue(out var s))
                    {
                        any = true;
                        sb.Append(s.t).Append(',').Append(Names[s.id]).Append(',')
                          .Append(s.x.ToString("G9", Inv)).Append(',')
                          .Append(s.y.ToString("G9", Inv)).Append(',')
                          .Append(s.z.ToString("G9", Inv)).Append('\n');
                        if (sb.Length > 60000) { sw.Write(sb.ToString()); sb.Length = 0; }
                    }
                    if (sb.Length > 0) sw.Write(sb.ToString());
                    if (any) sw.Flush();
                    else
                    {
                        if (!writerRunning) break;
                        Thread.Sleep(20);
                    }
                }
            }
        }
        catch (Exception e) { writerError = "CSV write failed: " + e.Message; }
    }

    // ============================================================ audio
    AndroidJavaObject CreateAudioRecord(out int sampleRate, out int sourceUsed)
    {
        const int CHANNEL_IN_STEREO = 12, ENCODING_PCM_16BIT = 2, STATE_INITIALIZED = 1;
        // sources: 9 = UNPROCESSED, 6 = VOICE_RECOGNITION, 1 = MIC
        int[] sources = unprocessedMic ? new[] { 9, 6, 1 } : new[] { 1 };
        int[] rates;
        if (int.TryParse(audioRateText.Trim(), out int r) && r > 0) rates = new[] { r, 48000, 44100 };
        else rates = new[] { 192000, 96000, 48000, 44100 };

        using (var cls = new AndroidJavaClass("android.media.AudioRecord"))
        {
            foreach (int src in sources)
            {
                foreach (int rate in rates)
                {
                    try
                    {
                        int min = cls.CallStatic<int>("getMinBufferSize", rate, CHANNEL_IN_STEREO, ENCODING_PCM_16BIT);
                        if (min <= 0) continue;
                        int buf = Mathf.Max(min * 4, rate * 4 / 2); // >= ~0.5 s
                        var rec = new AndroidJavaObject("android.media.AudioRecord", src, rate, CHANNEL_IN_STEREO, ENCODING_PCM_16BIT, buf);
                        if (rec.Call<int>("getState") == STATE_INITIALIZED)
                        {
                            sampleRate = rate; sourceUsed = src;
                            return rec;
                        }
                        rec.Call("release"); rec.Dispose();
                    }
                    catch (Exception) { /* try next combination */ }
                }
            }
        }
        sampleRate = 0; sourceUsed = 0;
        return null;
    }

    void AudioLoop()
    {
        AndroidJNI.AttachCurrentThread();
        FileStream fs = null;
        IntPtr cls = IntPtr.Zero, arr = IntPtr.Zero;
        try
        {
            fs = new FileStream(wavPath, FileMode.Create, FileAccess.Write, FileShare.Read);
            WriteWavHeader(fs, audioSr, 0);

            IntPtr obj = audioRec.GetRawObject();
            cls = AndroidJNI.GetObjectClass(obj);
            IntPtr mid = AndroidJNI.GetMethodID(cls, "read", "([SII)I");
            int chunk = (audioSr / 50) * 2;               // ~20 ms of interleaved stereo shorts
            arr = AndroidJNI.NewShortArray(chunk);
            var args = new jvalue[3];
            args[0].l = arr; args[1].i = 0; args[2].i = chunk;

            byte[] bytes = new byte[chunk * 2];
            long total = 0;
            float gain = audioGain;

            while (audioRunning)
            {
                int n = AndroidJNI.CallIntMethod(obj, mid, args);   // blocking read
                if (n < 0) { audioError = "AudioRecord.read error " + n; break; }
                if (n == 0) continue;

                short[] data = AndroidJNI.FromShortArray(arr);
                for (int i = 0; i < n; i++)
                {
                    int v = (int)(data[i] * gain);
                    if (v > 32767) v = 32767; else if (v < -32768) v = -32768;
                    bytes[2 * i] = (byte)v;
                    bytes[2 * i + 1] = (byte)(v >> 8);
                }
                fs.Write(bytes, 0, n * 2);
                total += n * 2;
                Interlocked.Exchange(ref audioBytes, total);
            }

            fs.Flush();
            fs.Seek(0, SeekOrigin.Begin);
            WriteWavHeader(fs, audioSr, total);   // patch sizes
            fs.Flush();
        }
        catch (Exception e) { audioError = e.Message; }
        finally
        {
            if (arr != IntPtr.Zero) AndroidJNI.DeleteLocalRef(arr);
            if (cls != IntPtr.Zero) AndroidJNI.DeleteLocalRef(cls);
            fs?.Dispose();
            AndroidJNI.DetachCurrentThread();
        }
    }

    static void WriteWavHeader(Stream s, int sampleRate, long dataBytes)
    {
        using (var w = new BinaryWriter(s, Encoding.ASCII, true))
        {
            w.Write(Encoding.ASCII.GetBytes("RIFF"));
            w.Write((uint)(36 + dataBytes));
            w.Write(Encoding.ASCII.GetBytes("WAVE"));
            w.Write(Encoding.ASCII.GetBytes("fmt "));
            w.Write((uint)16);
            w.Write((ushort)1);                 // PCM
            w.Write((ushort)2);                 // channels
            w.Write((uint)sampleRate);
            w.Write((uint)(sampleRate * 4));    // byte rate
            w.Write((ushort)4);                 // block align
            w.Write((ushort)16);                // bits
            w.Write(Encoding.ASCII.GetBytes("data"));
            w.Write((uint)dataBytes);
            w.Flush();
        }
    }

    // ============================================================ helpers
    static long SystemClockNs()
    {
        using (var c = new AndroidJavaClass("android.os.SystemClock"))
            return c.CallStatic<long>("elapsedRealtimeNanos");
    }

    string AppFolder()
    {
        using (var env = new AndroidJavaClass("android.os.Environment"))
        using (var root = env.CallStatic<AndroidJavaObject>("getExternalStorageDirectory"))
            return root.Call<string>("getAbsolutePath") + "/Android/data/" + Application.identifier + "/files/SensorLogs";
    }

    string PublicDocsFolder()
    {
        using (var env = new AndroidJavaClass("android.os.Environment"))
        using (var docs = env.CallStatic<AndroidJavaObject>("getExternalStoragePublicDirectory", "Documents"))
            return docs.Call<string>("getAbsolutePath") + "/SensorLogger";
    }

    // side typed by the user -> safe lowercase tag for the file name
    string SideTag()
    {
        var sb = new StringBuilder();
        foreach (char c in (side ?? "").Trim().ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(c)) sb.Append(c);
            else if (c == ' ' || c == '_' || c == '-') sb.Append('_');
        }
        string t = sb.ToString().Trim('_');
        return t.Length == 0 ? "unknown" : t;
    }

    // tap_<side>_<n>  with n = first number (from 1) that does not exist yet
    string NextFileName(string dir = null)
    {
        if (string.IsNullOrEmpty(dir)) dir = (folder ?? "").Trim();
        string prefix = "tap_" + SideTag() + "_";
        int n = 1;
        try
        {
            if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
                while (File.Exists(Path.Combine(dir, prefix + n + ".csv")) || File.Exists(Path.Combine(dir, prefix + n + ".wav"))) n++;
        }
        catch { }
        return prefix + n;
    }
}