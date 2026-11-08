using System;
using System.Collections.Generic;

public class PeakDetector
{
    // Detector sensitivity: derivative threshold in m/s^3. LOWER = lighter taps trigger. TapInference sets this from its
    // `peakThreshold` variable before every sample (default 1000 = the old constant).
    public double Threshold = 1000.0;
    private const int COOLDOWN_SAMPLES = 10;
    private const int HISTORY_SIZE = 5;

    // Previous sample, used for derivative calculation
    private bool hasPreviousSample = false;
    private long prevTimestampNs;
    private double prevX, prevY, prevZ;

    // Derivative history
    private struct DerivativeSample
    {
        public double X;
        public double Y;
        public double Z;

        public DerivativeSample(double x, double y, double z)
        {
            X = x;
            Y = y;
            Z = z;
        }

        public double GetAxis(int axis)
        {
            switch (axis)
            {
                case 0: return X;
                case 1: return Y;
                case 2: return Z;
                default: throw new ArgumentOutOfRangeException("axis");
            }
        }
    }

    private readonly List<DerivativeSample> history =
        new List<DerivativeSample>();

    private int cooldown = 0;


    // Process one incoming sensor sample
    // Returns classification if a peak was detected, otherwise null.
    public string ProcessDataPoint(SensorDataPoint point)
    {
        double dx = double.NaN;
        double dy = double.NaN;
        double dz = double.NaN;

        // Calculate derivatives using consecutive samples
        if (hasPreviousSample && point.TimestampNs > prevTimestampNs)
        {
            double dt = (point.TimestampNs - prevTimestampNs) / 1e9;

            dx = (point.X - prevX) / dt;
            dy = (point.Y - prevY) / dt;
            dz = (point.Z - prevZ) / dt;
        }

        // Update previous sample
        prevTimestampNs = point.TimestampNs;
        prevX = point.X;
        prevY = point.Y;
        prevZ = point.Z;
        hasPreviousSample = true;

        // Store derivatives
        history.Add(new DerivativeSample(dx, dy, dz));

        // Keep only the latest five samples
        if (history.Count > HISTORY_SIZE)
        {
            history.RemoveAt(0);
        }

        return DetectPeak();
    }


    // Detect peaks in the latest five samples
    private string DetectPeak()
    {
        if (history.Count < HISTORY_SIZE)
            return null;

        // Apply cooldown
        if (cooldown > 0)
        {
            cooldown--;
            return null;
        }

        // Middle sample of the five-sample interval
        int centerIndex = 2;

        DerivativeSample center = history[centerIndex];

        // Check whether any axis exceeds the threshold
        bool thresholdExceeded =
            Math.Abs(center.X) > Threshold ||
            Math.Abs(center.Y) > Threshold ||
            Math.Abs(center.Z) > Threshold;

        if (!thresholdExceeded)
            return null;


        // Find strongest peak across all axes and five samples
        double maxMagnitude = -1.0;
        double peakValue = 0.0;

        int peakAxis = -1;
        int peakIndex = -1;

        for (int axis = 0; axis < 3; axis++)
        {
            for (int i = 0; i < HISTORY_SIZE; i++)
            {
                double value = history[i].GetAxis(axis);

                if (double.IsNaN(value) || double.IsInfinity(value))
                    continue;

                double magnitude = Math.Abs(value);

                if (magnitude > maxMagnitude)
                {
                    maxMagnitude = magnitude;
                    peakValue = value;
                    peakAxis = axis;
                    peakIndex = i;
                }
            }
        }

        // Start cooldown even if no opposite peak is found
        cooldown = COOLDOWN_SAMPLES;

        if (peakAxis == -1)
            return null;


        // Find strongest opposite-sign peak on the same axis
        double oppositeMagnitude = -1.0;
        int oppositePeakIndex = -1;

        for (int i = 0; i < HISTORY_SIZE; i++)
        {
            double value = history[i].GetAxis(peakAxis);

            if (double.IsNaN(value) || double.IsInfinity(value))
                continue;

            bool oppositeSign =
                (value < 0 && peakValue > 0) ||
                (value > 0 && peakValue < 0);

            if (oppositeSign && Math.Abs(value) > oppositeMagnitude)
            {
                oppositeMagnitude = Math.Abs(value);
                oppositePeakIndex = i;
            }
        }

        if (oppositePeakIndex == -1)
            return null;


        // Determine which peak came first
        int negativePeakIndex =
            peakValue < 0 ? peakIndex : oppositePeakIndex;

        int positivePeakIndex =
            peakValue > 0 ? peakIndex : oppositePeakIndex;

        return ClassifyPeak(peakAxis,
                            negativePeakIndex,
                            positivePeakIndex);
    }


    // Classify detected peak according to axis and peak order
    private string ClassifyPeak(
        int axis,
        int negativePeakIndex,
        int positivePeakIndex)
    {
        bool negativeFirst = negativePeakIndex < positivePeakIndex;

        switch (axis)
        {
            case 0:
                return negativeFirst ? "bottom" : "top";

            case 1:
                return negativeFirst ? "right" : "left";

            case 2:
                return negativeFirst ? "front" : "back";

            default:
                return null;
        }
    }
}

