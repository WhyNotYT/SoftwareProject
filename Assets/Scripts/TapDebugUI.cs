// TapDebugUI.cs - self-spawning OnGUI debug screen. Add to Assets/, no scene setup needed.
using System.Collections.Generic;
using UnityEngine;

public class TapDebugUI : MonoBehaviour
{
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Boot()
    {
        // the data collector has its own OnGUI + sensors: don't spawn the inference screen on top of it
        if (Object.FindObjectOfType<SensorAudioLogger>() != null) return;
        var go = new GameObject("TapDebug"); DontDestroyOnLoad(go); go.AddComponent<TapDebugUI>();
    }

    TapInference inf; readonly TapInference.Info d = new TapInference.Info();
    readonly List<string> log = new List<string>();
    int seenTaps; float flashT = -10f; string flashText = "";
    static readonly Color[] Cols = { Color.gray, new Color(.3f,.7f,1), new Color(1,.6f,.2f), new Color(.5f,1,.5f),
        new Color(1,.4f,.6f), new Color(.8f,.5f,1) };                                                                        // one per TapInference.Classes entry

    static float MsPerTick { get { return 1000f / TapInference.Fs; } }

    void Awake()
    {
        var cam = Camera.main;
        if (cam == null)                                           // empty scene -> give it a camera
        {
            cam = new GameObject("Cam").AddComponent<Camera>(); cam.tag = "MainCamera";
        }
        cam.clearFlags = CameraClearFlags.SolidColor;              // always clear, otherwise old OnGUI frames smear
        cam.backgroundColor = new Color(.06f, .06f, .09f);
        Screen.sleepTimeout = SleepTimeout.NeverSleep; Application.targetFrameRate = 60;
        inf = gameObject.AddComponent<TapInference>();
    }

    void Update()
    {
        inf.Fill(d);
        if (d.tapCount != seenTaps)
        {
            seenTaps = d.tapCount; flashT = Time.realtimeSinceStartup; flashText = TapInference.Classes[d.lastClass].ToUpper();
            log.Insert(0, $"{Time.realtimeSinceStartup:F1}s  {TapInference.Classes[d.lastClass]}  {d.lastProb:P0}");
            if (log.Count > 6) log.RemoveAt(log.Count - 1);
        }
    }

    void OnGUI()
    {
        float u = Mathf.Min(Screen.width, Screen.height) / 40f, pad = u;
        var txt = new GUIStyle(GUI.skin.label) { fontSize = (int)(u * 1.5f), normal = { textColor = Color.white } };
        var big = new GUIStyle(txt) { fontSize = (int)(u * 5f), alignment = TextAnchor.MiddleCenter, fontStyle = FontStyle.Bold };
        GUI.skin.horizontalSlider.fixedHeight = u * 1.5f;
        GUI.skin.horizontalSliderThumb.fixedHeight = u * 2.5f; GUI.skin.horizontalSliderThumb.fixedWidth = u * 2.5f;

        // opaque backdrop so nothing from the previous frame shows through
        if (Event.current.type == EventType.Repaint)
        {
            GUI.color = new Color(.06f, .06f, .09f, 1f);
            GUI.DrawTexture(new Rect(0, 0, Screen.width, Screen.height), Texture2D.whiteTexture);
            GUI.color = Color.white;
        }

        float colW = Screen.width / 2f - pad * 1.5f;
        float labelH = u * 7f, top = pad;

        // ---- big detection label, drawn twice (left half + right half, for cardboard), fades out after 1.2 s
        float age = Time.realtimeSinceStartup - flashT;
        float halfW = Screen.width / 2f - 1.5f * pad;
        var tapL = new Rect(pad, Screen.height - labelH - pad, halfW, labelH);
        var tapR = new Rect(Screen.width / 2f + pad / 2f, tapL.y, halfW, labelH);
        string bigText;
        if (age < 1.2f)
        {
            var c = Cols[Mathf.Clamp(d.lastClass, 0, Cols.Length - 1)];
            big.normal.textColor = new Color(c.r, c.g, c.b, 1f - age / 1.2f);
            bigText = flashText;
        }
        else { big.normal.textColor = new Color(1, 1, 1, .25f); big.fontSize = (int)(u * 2.5f); bigText = "waiting for tap..."; }
        GUI.Label(tapL, bigText, big);
        GUI.Label(tapR, bigText, big);

        // ---- left column: probability bars
        float bar = u * 2f, y = top;
        for (int i = 0; i < TapInference.Classes.Length; i++)
        {
            GUI.Label(new Rect(pad, y, u * 7f, u * 2f), TapInference.Classes[i], txt);
            Bar(new Rect(pad + u * 7f, y + u * .2f, colW - u * 7f, u * 1.6f), d.probs[i], Cols[i]);
            y += bar;
        }
        float tx = pad + u * 7f + (colW - u * 7f) * inf.threshold;                    // threshold marker
        GUI.color = Color.white; GUI.DrawTexture(new Rect(tx, top, 2, bar * TapInference.Classes.Length), Texture2D.whiteTexture);

        // ---- sliders (label + slider pairs, 4.6u pitch)
        y += u * .4f;
        GUI.Label(new Rect(pad, y, colW, u * 2f), $"model threshold {inf.threshold:F2}  (min class probability)", txt);
        inf.threshold = GUI.HorizontalSlider(new Rect(pad, y + u * 2f, colW, u * 2.5f), inf.threshold, 0.05f, 0.99f); y += u * 4.6f;
        GUI.Label(new Rect(pad, y, colW, u * 2f), $"cooldown {inf.cooldownSamples * MsPerTick:F0} ms", txt);
        inf.cooldownSamples = (int)GUI.HorizontalSlider(new Rect(pad, y + u * 2f, colW, u * 2.5f), inf.cooldownSamples, 10, 120); y += u * 4.6f;
        GUI.Label(new Rect(pad, y, colW, u * 2f), $"window end: impact + {inf.confirmSamples * MsPerTick:F0} ms", txt);
        inf.confirmSamples = (int)GUI.HorizontalSlider(new Rect(pad, y + u * 2f, colW, u * 2.5f), inf.confirmSamples, 1, 5); y += u * 4.6f;
        GUI.Label(new Rect(pad, y, colW, u * 2f), $"tap detector threshold {inf.peakThreshold:F0}  (lower = lighter taps trigger)", txt);
        float lv = GUI.HorizontalSlider(new Rect(pad, y + u * 2f, colW, u * 2.5f), Mathf.Log(inf.peakThreshold), Mathf.Log(100f), Mathf.Log(5000f));   // log scale
        if (Mathf.Abs(lv - Mathf.Log(inf.peakThreshold)) > 1e-4f) inf.peakThreshold = Mathf.Exp(lv);
        if (GUI.changed) inf.Apply(d);                                              // sliders -> live model

        // ---- right column: debug text + tap log (stops above the bottom label)
        float x = Screen.width / 2f + pad / 2f; y = top;
        string s = $"taps: {d.tapCount}\n" +
                   $"accel {d.accHz:F0} Hz   gyro {d.gyrHz:F0} Hz   (need ~400 Hz)\n" +
                   $"model {d.infMs:F2} ms / classification, {d.infHz:F1} per s\n" +
                   $"sampler lag {d.lagMs:F1} ms\n" +
                   $"fps {1f / Mathf.Max(Time.unscaledDeltaTime, 1e-4f):F0}\n" +
                   $"{d.status}\n\nrecent taps:\n" + string.Join("\n", log);
        GUI.Label(new Rect(x, y, colW, Screen.height - y - labelH - pad), s, txt);
    }

    static void Bar(Rect r, float v, Color c)
    {
        GUI.color = new Color(1, 1, 1, .12f); GUI.DrawTexture(r, Texture2D.whiteTexture);
        GUI.color = c; GUI.DrawTexture(new Rect(r.x, r.y, r.width * Mathf.Clamp01(v), r.height), Texture2D.whiteTexture);
        GUI.color = Color.white;
    }
}
