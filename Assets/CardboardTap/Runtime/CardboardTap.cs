// CardboardTap.cs
//
// Static, singleton-style API for cardboard tap / slide detection.
//
//   using UnityEngine;
//
//   public class MyBehaviour : MonoBehaviour
//   {
//       void OnEnable()
//       {
//           CardboardTap.OnTap += HandleTap;
//           CardboardTap.OnSlide += HandleSlide;
//           CardboardTap.OnSlideDirection += HandleSlideDirection;
//       }
//       void OnDisable()
//       {
//           CardboardTap.OnTap -= HandleTap;
//           CardboardTap.OnSlide -= HandleSlide;
//           CardboardTap.OnSlideDirection -= HandleSlideDirection;
//       }
//
//       void HandleTap(CardboardTap.Direction direction) => Debug.Log(direction);
//       void HandleSlide() => Debug.Log("slide");
//       void HandleSlideDirection(CardboardTap.SlideDirection dir) => Debug.Log(dir);
//   }
//
// Play mode in the editor uses the keyboard:
//   W = Top, S = Bottom, A = Left, D = Right, F = Front,
//   R = Slide (RightToLeft), LeftArrow = RightToLeft, RightArrow = LeftToRight.
//
// Android builds use TapNet v13 (IMU) for taps and SlideForest (stereo mic) for slides.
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

    /// <summary>Stereo slide direction classified from the phone's microphones.</summary>
    public enum SlideDirection
    {
        RightToLeft,
        LeftToRight,
        Unsure
    }

    /// <summary>Raised on the main thread for every accepted tap.</summary>
    public static event Action<Direction> OnTap;

    /// <summary>Raised on the main thread for every accepted slide (any direction).</summary>
    public static event Action OnSlide;

    /// <summary>Raised on the main thread for every accepted slide with its direction.</summary>
    public static event Action<SlideDirection> OnSlideDirection;

    public const string DefaultModelResource = "tapnet_v13";
    public const string DefaultSlideGeneralResource = "slide_general";
    public const string DefaultSlideDirectionResource = "slide_direction";

    // ---------------------------------------------------------------- tuning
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

    static volatile float slideThreshold = 0.70f;
    static volatile float slideDirectionThreshold = 0.55f;
    static volatile float slideCooldownSeconds = 1.6f;
    static volatile bool invertSlideDirection;
    static volatile bool slideEnabled = true;

    public static float TapThreshold
    {
        get => tapThreshold;
        set => tapThreshold = Mathf.Clamp(value, 0.01f, 1f);
    }

    public static float PeakThreshold
    {
        get => peakThreshold;
        set => peakThreshold = Mathf.Max(1f, value);
    }

    public static float CooldownSeconds
    {
        get => cooldownSeconds;
        set => cooldownSeconds = Mathf.Max(0.01f, value);
    }

    public static float PostImpactSeconds
    {
        get => postImpactSeconds;
        set => postImpactSeconds = Mathf.Clamp(value, 0.001f, 0.1f);
    }

    public static int SensorRateHz
    {
        get => sensorRateHz;
        set => sensorRateHz = Mathf.Clamp(value, 50, 1000);
    }

    public static PeakDetectionMode DetectionMode
    {
        get => detectionMode;
        set => detectionMode = value;
    }

    public static double FftWindowSeconds
    {
        get => fftWindowSeconds;
        set => fftWindowSeconds = value > 0.0 ? value : 0.1;
    }

    public static int FftMinSamples
    {
        get => fftMinSamples;
        set => fftMinSamples = Mathf.Max(2, value);
    }

    public static double FftMaxFrequencyHz
    {
        get => fftMaxFrequencyHz;
        set => fftMaxFrequencyHz = value > 0.0 ? value : 200.0;
    }

    public static double FftAreaStartHz
    {
        get => fftAreaStartHz;
        set => fftAreaStartHz = Math.Max(0.0, value);
    }

    public static double FftTapAreaSumThreshold
    {
        get => fftTapAreaSumThreshold;
        set => fftTapAreaSumThreshold = Math.Max(0.0, value);
    }

    public static double FftTapAreaRatioThreshold
    {
        get => fftTapAreaRatioThreshold;
        set => fftTapAreaRatioThreshold = Math.Max(0.0, Math.Min(100.0, value));
    }

    /// <summary>Minimum Stage-1 probability for a slide to trigger (0.05-0.99).</summary>
    public static float SlideThreshold
    {
        get => slideThreshold;
        set => slideThreshold = Mathf.Clamp(value, 0.05f, 0.99f);
    }

    /// <summary>Minimum Stage-2 probability to report R->L or L->R instead of Unsure (0.50-0.95).</summary>
    public static float SlideDirectionThreshold
    {
        get => slideDirectionThreshold;
        set => slideDirectionThreshold = Mathf.Clamp(value, 0.50f, 0.95f);
    }

    /// <summary>Minimum time between accepted slides (seconds).</summary>
    public static float SlideCooldownSeconds
    {
        get => slideCooldownSeconds;
        set => slideCooldownSeconds = Mathf.Clamp(value, 1.0f, 5.0f);
    }

    /// <summary>Flip RightToLeft / LeftToRight for devices with reversed stereo mic wiring.</summary>
    public static bool InvertSlideDirection
    {
        get => invertSlideDirection;
        set => invertSlideDirection = value;
    }

    /// <summary>Enable or disable audio slide detection independently of IMU taps.</summary>
    public static bool SlideEnabled
    {
        get => slideEnabled;
        set => slideEnabled = value;
    }

    public static string ModelResourceName { get; set; } = DefaultModelResource;
    public static string SlideGeneralResourceName { get; set; } = DefaultSlideGeneralResource;
    public static string SlideDirectionResourceName { get; set; } = DefaultSlideDirectionResource;

    public static bool Enabled
    {
        get => enabled;
        set => enabled = value;
    }

    // ---------------------------------------------------------------- state
    static volatile bool enabled = true;
    static volatile string status = "Initializing...";
    static volatile string slideStatus = "Initializing...";
    static volatile bool running;

    public static string Status => status;
    public static string SlideStatus => slideStatus;
    public static bool IsRunning => running;

    public static Direction? LastDirection { get; private set; }
    public static float LastConfidence { get; private set; }
    public static int TapCount { get; private set; }

    public static SlideDirection? LastSlideDirection { get; private set; }
    public static float LastSlideConfidence { get; private set; }
    public static float LastDirectionConfidence { get; private set; }
    public static int SlideCount { get; private set; }

    // ---------------------------------------------------------------- lifecycle
    internal static CardboardTapRunner Runner { get; private set; }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void ResetStatics()
    {
        OnTap = null;
        OnSlide = null;
        OnSlideDirection = null;
        Runner = null;
        running = false;
        enabled = true;
        status = "Initializing...";
        slideStatus = "Initializing...";
        LastDirection = null;
        LastConfidence = 0f;
        TapCount = 0;
        LastSlideDirection = null;
        LastSlideConfidence = 0f;
        LastDirectionConfidence = 0f;
        SlideCount = 0;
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

        SlideThreshold = 0.70f;
        SlideDirectionThreshold = 0.55f;
        SlideCooldownSeconds = 1.6f;
        InvertSlideDirection = false;
        SlideEnabled = true;
        SlideGeneralResourceName = DefaultSlideGeneralResource;
        SlideDirectionResourceName = DefaultSlideDirectionResource;
    }

    // ---------------------------------------------------------------- internals
    internal static void SetStatus(string value) => status = value ?? string.Empty;
    internal static void SetSlideStatus(string value) => slideStatus = value ?? string.Empty;
    internal static void SetRunning(bool value) => running = value;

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

    internal static void EmitSlide() => EmitSlide(SlideDirection.RightToLeft, 1f, 1f);

    internal static void EmitSlide(SlideDirection direction, float slideConfidence, float directionConfidence)
    {
        if (!enabled || !slideEnabled) return;

        LastSlideDirection = direction;
        LastSlideConfidence = slideConfidence;
        LastDirectionConfidence = directionConfidence;
        SlideCount++;

        var simpleHandlers = OnSlide;
        if (simpleHandlers != null)
        {
            foreach (Action handler in simpleHandlers.GetInvocationList())
            {
                try { handler(); }
                catch (Exception exception) { Debug.LogException(exception); }
            }
        }

        var dirHandlers = OnSlideDirection;
        if (dirHandlers != null)
        {
            foreach (Action<SlideDirection> handler in dirHandlers.GetInvocationList())
            {
                try { handler(direction); }
                catch (Exception exception) { Debug.LogException(exception); }
            }
        }
    }
}
