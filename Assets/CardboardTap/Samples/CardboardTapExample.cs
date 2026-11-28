// CardboardTapExample.cs - minimal usage example for the CardboardTap plugin.
using UnityEngine;

public class CardboardTapExample : MonoBehaviour
{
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

    void Start()
    {
        // Every tuning value is a static property and can be edited at any time.
        CardboardTap.TapThreshold = 0.8f;
        CardboardTap.PeakThreshold = 350f;
        CardboardTap.CooldownSeconds = 0.3f;
    }

    void HandleTap(CardboardTap.Direction direction)
    {
        Debug.Log($"Tap: {direction} ({CardboardTap.LastConfidence:P0})");
    }

    void HandleSlide()
    {
        Debug.Log("Slide");
    }
}
