// CardboardTap.cs
//
// Static, singleton-style API for cardboard tap / slide detection.
//
//   using UnityEngine;
//
//   public class MyBehaviour : MonoBehaviour
//   {
//       void OnEnable()  { CardboardTap.OnTap += HandleTap; CardboardTap.OnSlide += HandleSlide; }
//       void OnDisable() { CardboardTap.OnTap -= HandleTap; CardboardTap.OnSlide -= HandleSlide; }
//
//       void HandleTap(CardboardTap.Direction direction) => Debug.Log(direction);
//       void HandleSlide() => Debug.Log("slide");
//   }
//
// No instance or scene setup is required: a hidden runner object is created automatically.
//
// Play mode in the editor uses the keyboard:
//   W = Top, S = Bottom, A = Left, D = Right, F = Front, R = Slide.
//
// Android builds use the TapNet v13 model (IMU only) together with the FFT peak detector.
using System;
using UnityEngine;

/// <summary>Static entry point for cardboard tap and slide input.</summary>
public static class CardboardTap
{
    /// <summary>The five physical sides the TapNet model can classify.</summary>
    public enum Direction
    {
        Top,
        Bottom,
        Left,
        Right,
        Front
    }

    /// <summary>Raised on the main thread for every accepted tap.</summary>
    public static event Action<Direction> OnTap;

    /// <summary>Raised on the main thread for every accepted slide (editor only for now).</summary>
    public static event Action OnSlide;

    public const string DefaultModelResource = "tapnet_v13";

    // ---------------------------------------------------------------- tuning
    // These values can be changed at any time from game code or a debug UI.

    static volatile float tapThreshold = 0.8f;
    static volatile float peakThreshold = 350f;
    static volatile float cooldownSeconds = 0.3f;
    static volatile float postImpactSeconds = 0.05f;
    static volatile int sensorRateHz = 400;
    static PeakDetectionMode detectionMode = PeakDetectionMode.Fft;
    static double fftWindowSeconds = 0.1;
    static int fftMinSamples = 8;
    static double fftMaxFrequencyHz = 200.0;
    static double fftAreaStartHz = 50.0;
    static double fftTapAreaSumThreshold = 20.0;
    static double fftTapAreaRatioThreshold = 20.0;

    /// <summary>Minimum softmax probability for a tap class to be accepted (0.01–1).</summary>
    public static float TapThreshold
    {
        get => tapThreshold;
        set => tapThreshold = Mathf.Clamp(value, 0.01f, 1f);
    }

    /// <summary>Derivative detector threshold in m/s³. Only used when <see cref="DetectionMode"/> is Derivative.</summary>
    public static float PeakThreshold
    {
        get => peakThreshold;
        set => peakThreshold = Mathf.Max(1f, value);
    }

    /// <summary>Minimum time between two accepted impacts.</summary>
    public static float CooldownSeconds
    {
        get => cooldownSeconds;
        set => cooldownSeconds = Mathf.Max(0.01f, value);
    }

    /// <summary>How long after the impact the model window ends (the model was trained on 50 ms).</summary>
    public static float PostImpactSeconds
    {
        get => postImpactSeconds;
        set => postImpactSeconds = Mathf.Clamp(value, 0.001f, 0.1f);
    }

    /// <summary>Requested Android sensor rate. The model grid is 400 Hz.</summary>
    public static int SensorRateHz
    {
        get => sensorRateHz;
        set => sensorRateHz = Mathf.Clamp(value, 50, 1000);
    }

    /// <summary>Peak detector implementation used before invoking the model.</summary>
    public static PeakDetectionMode DetectionMode
    {
        get => detectionMode;
        set => detectionMode = value;
    }

    /// <summary>Length of the rolling FFT analysis window, in seconds.</summary>
    public static double FftWindowSeconds
    {
        get => fftWindowSeconds;
        set => fftWindowSeconds = value > 0.0 ? value : 0.1;
    }

    /// <summary>Minimum number of samples required before the FFT detector runs.</summary>
    public static int FftMinSamples
    {
        get => fftMinSamples;
        set => fftMinSamples = Mathf.Max(2, value);
    }

    /// <summary>Highest frequency included in the FFT integration.</summary>
    public static double FftMaxFrequencyHz
    {
        get => fftMaxFrequencyHz;
        set => fftMaxFrequencyHz = value > 0.0 ? value : 200.0;
    }

    /// <summary>Start of the high-frequency band used by the FFT tap test.</summary>
    public static double FftAreaStartHz
    {
        get => fftAreaStartHz;
        set => fftAreaStartHz = Math.Max(0.0, value);
    }

    /// <summary>Minimum high-band FFT area for a tap.</summary>
    public static double FftTapAreaSumThreshold
    {
        get => fftTapAreaSumThreshold;
        set => fftTapAreaSumThreshold = Math.Max(0.0, value);
    }

    /// <summary>Minimum high-band / total FFT area ratio (in percent) for a tap.</summary>
    public static double FftTapAreaRatioThreshold
    {
        get => fftTapAreaRatioThreshold;
        set => fftTapAreaRatioThreshold = Math.Max(0.0, Math.Min(100.0, value));
    }

    /// <summary>Resources name (without extension) of the model loaded on Android.</summary>
    public static string ModelResourceName { get; set; } = DefaultModelResource;

    /// <summary>When false, sensor samples are ignored and no events are raised.</summary>
    public static bool Enabled
    {
        get => enabled;
        set => enabled = value;
    }

    // ---------------------------------------------------------------- state
    static volatile bool enabled = true;
    static volatile string status = "Initializing...";
    static volatile bool running;

    /// <summary>Informational text about the current backend and sensor state.</summary>
    public static string Status => status;

    /// <summary>True while the hidden runner is active.</summary>
    public static bool IsRunning => running;

    /// <summary>Direction of the most recently accepted tap.</summary>
    public static Direction? LastDirection { get; private set; }

    /// <summary>Model confidence of the most recently accepted tap (1 in editor keyboard mode).</summary>
    public static float LastConfidence { get; private set; }

    /// <summary>Number of taps accepted since the runner started.</summary>
    public static int TapCount { get; private set; }

    // ---------------------------------------------------------------- lifecycle
    internal static CardboardTapRunner Runner { get; private set; }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void ResetStatics()
    {
        // Also runs when "Enter Play Mode Options" disables domain reload.
        OnTap = null;
        OnSlide = null;
        Runner = null;
        running = false;
        enabled = true;
        status = "Initializing...";
        LastDirection = null;
        LastConfidence = 0f;
        TapCount = 0;
        ResetToDefaults();
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void Initialize()
    {
        if (Runner != null) return;

#if UNITY_2022_2_OR_NEWER
        var existing = UnityEngine.Object.FindAnyObjectByType<CardboardTapRunner>();
#else
        var existing = UnityEngine.Object.FindObjectOfType<CardboardTapRunner>();
#endif
        if (existing != null)
        {
            Runner = existing;
            return;
        }

        var go = new GameObject("[CardboardTap]");
        UnityEngine.Object.DontDestroyOnLoad(go);
        Runner = go.AddComponent<CardboardTapRunner>();
    }

    /// <summary>Restores every tuning value to its shipped default.</summary>
    public static void ResetToDefaults()
    {
        TapThreshold = 0.8f;
        PeakThreshold = 350f;
        CooldownSeconds = 0.3f;
        PostImpactSeconds = 0.05f;
        SensorRateHz = 400;
        DetectionMode = PeakDetectionMode.Fft;
        FftWindowSeconds = 0.1;
        FftMinSamples = 8;
        FftMaxFrequencyHz = 200.0;
        FftAreaStartHz = 50.0;
        FftTapAreaSumThreshold = 20.0;
        FftTapAreaRatioThreshold = 20.0;
        ModelResourceName = DefaultModelResource;
    }

    // ---------------------------------------------------------------- internals
    internal static void SetStatus(string value)
    {
        status = value ?? string.Empty;
    }

    internal static void SetRunning(bool value)
    {
        running = value;
    }

    internal static void EmitTap(Direction direction, float confidence)
    {
        if (!enabled) return;

        LastDirection = direction;
        LastConfidence = confidence;
        TapCount++;

        var handlers = OnTap;
        if (handlers == null) return;

        foreach (Action<Direction> handler in handlers.GetInvocationList())
        {
            try { handler(direction); }
            catch (Exception exception) { Debug.LogException(exception); }
        }
    }

    internal static void EmitSlide()
    {
        if (!enabled) return;

        var handlers = OnSlide;
        if (handlers == null) return;

        foreach (Action handler in handlers.GetInvocationList())
        {
            try { handler(); }
            catch (Exception exception) { Debug.LogException(exception); }
        }
    }
}
