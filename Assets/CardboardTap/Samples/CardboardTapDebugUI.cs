// CardboardTapDebugUI.cs - optional on-screen debug overlay for the CardboardTap API.
// Add this component to any GameObject (Samples/Inference.unity already has one).
using System;
using System.Collections.Generic;
using UnityEngine;

public class CardboardTapDebugUI : MonoBehaviour
{
    readonly List<string> log = new List<string>();
    string flashText = "";
    float flashTime = -10f;

    void Awake()
    {
        var camera = Camera.main;
        if (camera == null)
        {
            camera = new GameObject("CardboardTap Camera").AddComponent<Camera>();
            camera.tag = "MainCamera";
        }
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(.06f, .06f, .09f);
    }

    void OnEnable()
    {
        CardboardTap.OnTap += HandleTap;
        CardboardTap.OnSlide += HandleSlide;
    }

    void OnDisable()
    {
        CardboardTap.OnTap -= HandleTap;
        CardboardTap.OnSlide -= HandleSlide;
    }

    void HandleTap(CardboardTap.Direction direction)
    {
        flashText = direction.ToString().ToUpperInvariant();
        flashTime = Time.realtimeSinceStartup;
        AddLog($"{Time.realtimeSinceStartup:F1}s  {direction}  {CardboardTap.LastConfidence:P0}");
    }

    void HandleSlide()
    {
        flashText = "SLIDE";
        flashTime = Time.realtimeSinceStartup;
        AddLog($"{Time.realtimeSinceStartup:F1}s  slide");
    }

    void AddLog(string line)
    {
        log.Insert(0, line);
        if (log.Count > 6) log.RemoveAt(log.Count - 1);
    }

    void OnGUI()
    {
        float unit = Mathf.Min(Screen.width, Screen.height) / 40f;
        float pad = unit;

        var text = new GUIStyle(GUI.skin.label)
        {
            fontSize = (int)(unit * 1.5f),
            normal = { textColor = Color.white }
        };
        var big = new GUIStyle(text)
        {
            fontSize = (int)(unit * 5f),
            alignment = TextAnchor.MiddleCenter,
            fontStyle = FontStyle.Bold
        };
        GUI.skin.horizontalSlider.fixedHeight = unit * 1.5f;
        GUI.skin.horizontalSliderThumb.fixedHeight = unit * 2.5f;
        GUI.skin.horizontalSliderThumb.fixedWidth = unit * 2.5f;

        if (Event.current.type == EventType.Repaint)
        {
            GUI.color = new Color(.06f, .06f, .09f, 1f);
            GUI.DrawTexture(new Rect(0, 0, Screen.width, Screen.height), Texture2D.whiteTexture);
            GUI.color = Color.white;
        }

        float columnWidth = Screen.width / 2f - pad * 1.5f;
        float labelHeight = unit * 7f;
        float halfWidth = Screen.width / 2f - 1.5f * pad;
        float age = Time.realtimeSinceStartup - flashTime;

        // Large feedback label, drawn twice for cardboard viewing.
        var leftLabel = new Rect(pad, Screen.height - labelHeight - pad, halfWidth, labelHeight);
        var rightLabel = new Rect(Screen.width / 2f + pad / 2f, leftLabel.y, halfWidth, labelHeight);
        string bigText;
        if (age < 1.2f)
        {
            big.normal.textColor = new Color(1f, 1f, 1f, 1f - age / 1.2f);
            bigText = flashText;
        }
        else
        {
            big.normal.textColor = new Color(1f, 1f, 1f, .25f);
            big.fontSize = (int)(unit * 2.5f);
            bigText = "waiting for tap...";
        }
        GUI.Label(leftLabel, bigText, big);
        GUI.Label(rightLabel, bigText, big);

        // Left column: live tuning controls.
        float y = pad;
        y = Slider(pad, y, columnWidth, unit, text, "model threshold",
            CardboardTap.TapThreshold, 0.05f, 0.99f, "F2",
            value => CardboardTap.TapThreshold = value);

        y = Slider(pad, y, columnWidth, unit, text, "cooldown (s)",
            CardboardTap.CooldownSeconds, 0.1f, 1.0f, "F2",
            value => CardboardTap.CooldownSeconds = value);

        y = Slider(pad, y, columnWidth, unit, text, "window end (s)",
            CardboardTap.PostImpactSeconds, 0.01f, 0.1f, "F3",
            value => CardboardTap.PostImpactSeconds = value);

        bool derivative = CardboardTap.DetectionMode == PeakDetectionMode.Derivative;
        GUI.Label(new Rect(pad, y, columnWidth, unit * 2f),
            "detector: " + (derivative ? "Derivative" : "FFT"), text);
        if (GUI.Button(new Rect(pad, y + unit * 2f, columnWidth, unit * 2.5f), "Switch detector"))
            CardboardTap.DetectionMode = derivative ? PeakDetectionMode.Fft : PeakDetectionMode.Derivative;
        y += unit * 5.2f;

        float logPeak = Mathf.Log(CardboardTap.PeakThreshold);
        GUI.Label(new Rect(pad, y, columnWidth, unit * 2f),
            $"peak threshold {CardboardTap.PeakThreshold:F0} (derivative)", text);
        float newLogPeak = GUI.HorizontalSlider(
            new Rect(pad, y + unit * 2f, columnWidth, unit * 2.5f),
            logPeak, Mathf.Log(100f), Mathf.Log(5000f));
        if (Mathf.Abs(newLogPeak - logPeak) > 1e-4f)
            CardboardTap.PeakThreshold = Mathf.Exp(newLogPeak);
        y += unit * 4.8f;

        y = Slider(pad, y, columnWidth, unit, text, "FFT area sum",
            (float)CardboardTap.FftTapAreaSumThreshold, 1f, 100f, "F0",
            value => CardboardTap.FftTapAreaSumThreshold = value);

        Slider(pad, y, columnWidth, unit, text, "FFT area ratio %",
            (float)CardboardTap.FftTapAreaRatioThreshold, 1f, 100f, "F0",
            value => CardboardTap.FftTapAreaRatioThreshold = value);

        // Right column: status and recent events.
        float x = Screen.width / 2f + pad / 2f;
        y = pad;
        string state =
            $"taps: {CardboardTap.TapCount}\n" +
            $"last: {CardboardTap.LastDirection?.ToString() ?? "-"}   {CardboardTap.LastConfidence:P0}\n" +
            $"running: {CardboardTap.IsRunning}   enabled: {CardboardTap.Enabled}\n" +
            $"{CardboardTap.Status}\n\n" +
            "editor keys: W top, S bottom, A left, D right, F front, R slide\n\n" +
            "recent taps:\n" + string.Join("\n", log);
        GUI.Label(new Rect(x, y, columnWidth, Screen.height - y - labelHeight - pad), state, text);
    }

    static float Slider(float x, float y, float width, float unit, GUIStyle style,
        string label, float value, float min, float max, string format, Action<float> setter)
    {
        GUI.Label(new Rect(x, y, width, unit * 2f), label + " " + value.ToString(format), style);
        float result = GUI.HorizontalSlider(
            new Rect(x, y + unit * 2f, width, unit * 2.5f), value, min, max);
        if (Mathf.Abs(result - value) > 1e-6f) setter(result);
        return y + unit * 4.8f;
    }
}
