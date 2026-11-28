# CardboardTap

Static, singleton-style cardboard tap input for Unity, backed by **TapNet v13** on Android
and by the keyboard in the editor.

```csharp
using UnityEngine;

public class MyBehaviour : MonoBehaviour
{
    void OnEnable()
    {
        CardboardTap.OnTap += OnTap;
        CardboardTap.OnSlide += OnSlide;
    }

    void OnDisable()
    {
        CardboardTap.OnTap -= OnTap;
        CardboardTap.OnSlide -= OnSlide;
    }

    void OnTap(CardboardTap.Direction direction) => Debug.Log(direction);
    void OnSlide() => Debug.Log("slide");
}
```

There is no prefab, no instance and no scene setup. A hidden runner object is created
automatically before the first scene loads and survives scene changes.

## Input

| Platform | Tap source | Slide |
|---|---|---|
| Unity Editor / desktop | `W` top, `S` bottom, `A` left, `D` right, `F` front | `R` |
| Android | IMU + FFT peak detector + TapNet v13 | not implemented yet (event stays silent) |

## API

| Member | Default | Meaning |
|---|---:|---|
| `CardboardTap.OnTap` | — | `Action<CardboardTap.Direction>` raised on the main thread |
| `CardboardTap.OnSlide` | — | `Action` raised on the main thread |
| `CardboardTap.TapThreshold` | `0.8` | Minimum softmax probability accepted as a tap |
| `CardboardTap.PeakThreshold` | `350` | Derivative detector threshold (m/s³), derivative mode only |
| `CardboardTap.CooldownSeconds` | `0.3` | Minimum time between impacts |
| `CardboardTap.PostImpactSeconds` | `0.05` | Delay after impact before the model window ends |
| `CardboardTap.SensorRateHz` | `400` | Requested Android sensor rate |
| `CardboardTap.DetectionMode` | `Fft` | `PeakDetectionMode.Fft` or `.Derivative` |
| `CardboardTap.FftWindowSeconds` | `0.1` | FFT analysis window |
| `CardboardTap.FftMinSamples` | `8` | Minimum samples before the FFT runs |
| `CardboardTap.FftMaxFrequencyHz` | `200` | Upper frequency integrated by the FFT |
| `CardboardTap.FftAreaStartHz` | `50` | Start of the high-frequency band |
| `CardboardTap.FftTapAreaSumThreshold` | `20` | Minimum high-band area |
| `CardboardTap.FftTapAreaRatioThreshold` | `20` | Minimum high-band/total area ratio, percent |
| `CardboardTap.ModelResourceName` | `tapnet_v13` | Model loaded from `Resources/<name>.bytes` |
| `CardboardTap.Enabled` | `true` | Disable detection without unsubscribing |
| `CardboardTap.IsRunning` | — | True while the hidden runner is active |
| `CardboardTap.Status` | — | Sensor/model diagnostic text |
| `CardboardTap.LastDirection` | — | Most recent accepted direction |
| `CardboardTap.LastConfidence` | — | Confidence of the most recent tap |
| `CardboardTap.TapCount` | — | Number of accepted taps |

All properties are static and can be edited at runtime. `CardboardTap.ResetToDefaults()`
restores the table above.

## Android setup

Android 12+ limits sensors to 200 Hz unless the manifest declares the high-sampling-rate
permission. The detector and model are tuned for 400 Hz.

```xml
<uses-permission android:name="android.permission.HIGH_SAMPLING_RATE_SENSORS" />
```

Raw Android `SensorEvent` timestamps are used (not `Input.gyro` / `Input.acceleration`),
so the sensor rate stays near 400 Hz.

## How it works

```
editor:  keyboard -> CardboardTap.OnTap / OnSlide

android: SensorEvent (accel + gyro, ~400 Hz)
             |
             v
         ring buffers
             |
             v
    PeakDetector (FFT mode, accel only)  <- Assets/CardboardTap/Runtime/PeakDetection/PeakDetection.cs
             |  qualifying impact
             v
    wait for impact + PostImpactSeconds in both streams
             |
             v
    zero-order-hold onto the model grid (41 samples @ 400 Hz)
             |
             v
    TapNet v13 (BiGRU + attention/mean/max pooling + MLP, float32 SIMD)
             |
             v
    tap class with probability >= TapThreshold
             |
             v
    main-thread queue -> CardboardTap.OnTap(Direction)
```

The FFT algorithm itself lives in `PeakDetection.cs` and is referenced, not reimplemented.

## Files

```
Runtime/CardboardTap.cs              public static API and events
Runtime/CardboardTapRunner.cs        sensor/threading/backend implementation
Runtime/TapNet.cs                    TapNet v13 float32 inference
Runtime/PeakDetection/PeakDetection.cs  FFT and derivative peak detectors
Resources/tapnet_v13.bytes           model loaded on Android
Samples/CardboardTapExample.cs       usage example
Samples/CardboardTapDebugUI.cs       optional on-screen overlay
Samples/Inference.unity              demo scene with the debug overlay
Editor/CardboardTapPackageExporter.cs  Tools > CardboardTap > Export .unitypackage
```

## Exporting

Use **Tools > CardboardTap > Export .unitypackage**, or from a batch build:

```bash
Unity -batchmode -quit -projectPath <project> \
  -executeMethod CardboardTapPackageExporter.ExportToBuildFolder
```

The default output is `Build/CardboardTap.unitypackage`.
