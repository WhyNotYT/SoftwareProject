using System;
using System.Collections.Generic;

/// <summary>One timestamped accelerometer sample in m/s².</summary>
public struct SensorDataPoint
{
    public long TimestampNs { get; }
    public double X { get; }
    public double Y { get; }
    public double Z { get; }

    public SensorDataPoint(long timestampNs, double x, double y, double z)
    {
        TimestampNs = timestampNs;
        X = x;
        Y = y;
        Z = z;
    }
}

public enum PeakDetectionMode
{
    Fft,
    Derivative
}

public class PeakDetector
{
    // FFT is the default because it matches the newer Python detector.
    // Set this to Derivative to use the original five-sample detector.
    public PeakDetectionMode Mode = PeakDetectionMode.Fft;

    // Used only by the derivative detector. LOWER = lighter taps trigger.
    public double Threshold = 1000.0;
    private const int COOLDOWN_SAMPLES = 10;
    private const int HISTORY_SIZE = 5;

    // FFT settings (kept in sync with server_fft_microphone_stereo.py).
    public double FftWindowSeconds = 0.1;
    public int FftMinSamples = 8;
    public double FftMaxFrequencyHz = 200.0;
    public double FftAreaStartHz = 50.0;
    public double FftTapAreaSumThreshold = 20.0;
    public double FftTapAreaRatioThreshold = 20.0;

    // Previous sample, used for derivative calculation.
    private bool hasPreviousSample = false;
    private long prevTimestampNs;
    private double prevX, prevY, prevZ;

    // Derivative history for the original detector.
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

    // Raw timestamped values used by the FFT detector.
    private struct RawSample
    {
        public long TimestampNs;
        public double X;
        public double Y;
        public double Z;

        public RawSample(long timestampNs, double x, double y, double z)
        {
            TimestampNs = timestampNs;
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
    private readonly List<RawSample> fftHistory =
        new List<RawSample>();

    private int cooldown = 0;
    private bool fftArmed = true;


    // Process one incoming sensor sample.
    // FFT mode returns "tap" because the FFT detector does not infer direction.
    // Derivative mode retains the original directional classification.
    public string ProcessDataPoint(SensorDataPoint point)
    {
        double dx = double.NaN;
        double dy = double.NaN;
        double dz = double.NaN;

        // Calculate derivatives using consecutive samples.
        if (hasPreviousSample && point.TimestampNs > prevTimestampNs)
        {
            double dt = (point.TimestampNs - prevTimestampNs) / 1e9;

            dx = (point.X - prevX) / dt;
            dy = (point.Y - prevY) / dt;
            dz = (point.Z - prevZ) / dt;
        }

        // Update previous sample.
        prevTimestampNs = point.TimestampNs;
        prevX = point.X;
        prevY = point.Y;
        prevZ = point.Z;
        hasPreviousSample = true;

        // Maintain both histories so the mode can be selected before processing
        // starts without changing the input API.
        history.Add(new DerivativeSample(dx, dy, dz));
        if (history.Count > HISTORY_SIZE)
            history.RemoveAt(0);

        fftHistory.Add(new RawSample(point.TimestampNs, point.X, point.Y, point.Z));
        TrimFftHistory(point.TimestampNs);

        if (Mode == PeakDetectionMode.Fft)
            return DetectFftTap();

        return DetectDerivativePeak();
    }


    // Remove samples older than the rolling FFT window, just as the Python
    // LivePlot buffer does.
    private void TrimFftHistory(long currentTimestampNs)
    {
        if (double.IsNaN(FftWindowSeconds) || double.IsInfinity(FftWindowSeconds) ||
            FftWindowSeconds <= 0.0)
            return;

        double windowNs = FftWindowSeconds * 1000000000.0;
        long windowLengthNs = windowNs >= long.MaxValue
            ? long.MaxValue
            : (long)windowNs;
        long cutoffNs = currentTimestampNs < long.MinValue + windowLengthNs
            ? long.MinValue
            : currentTimestampNs - windowLengthNs;

        while (fftHistory.Count > 0 && fftHistory[0].TimestampNs < cutoffNs)
            fftHistory.RemoveAt(0);
    }


    // Python equivalent:
    //   high_band_sum > 20 AND 100 * high_band_sum / total_sum > 20
    // A continuous qualifying interval produces only one detection. The
    // detector rearms when either condition becomes false.
    private string DetectFftTap()
    {
        if (fftHistory.Count < FftMinSamples)
            return null;

        double highBandAreaSum;
        double totalAreaSum;
        if (!TryCalculateFftAreas(out highBandAreaSum, out totalAreaSum))
            return null;

        // A zero total area has no meaningful ratio; rearm, matching Python.
        if (totalAreaSum <= 0.0)
        {
            fftArmed = true;
            return null;
        }

        double highBandRatioPercent = 100.0 * highBandAreaSum / totalAreaSum;
        bool areaCondition = highBandAreaSum > FftTapAreaSumThreshold;
        bool ratioCondition = highBandRatioPercent > FftTapAreaRatioThreshold;

        if (!areaCondition || !ratioCondition)
        {
            fftArmed = true;
            return null;
        }

        if (!fftArmed)
            return null;

        fftArmed = false;
        return "tap";
    }


    // Calculate the combined high-band and total FFT areas for X, Y and Z.
    // The sample timestamps are used to estimate the sample rate; each axis is
    // linearly interpolated onto a uniform time grid before windowing.
    private bool TryCalculateFftAreas(
        out double highBandAreaSum,
        out double totalAreaSum)
    {
        highBandAreaSum = 0.0;
        totalAreaSum = 0.0;

        if (FftMinSamples < 2 || FftWindowSeconds <= 0.0 ||
            FftMaxFrequencyHz <= 0.0 || FftAreaStartHz < 0.0 ||
            FftAreaStartHz >= FftMaxFrequencyHz ||
            FftTapAreaSumThreshold < 0.0 ||
            FftTapAreaRatioThreshold < 0.0 ||
            FftTapAreaRatioThreshold > 100.0 ||
            double.IsNaN(FftWindowSeconds) || double.IsInfinity(FftWindowSeconds) ||
            double.IsNaN(FftMaxFrequencyHz) || double.IsInfinity(FftMaxFrequencyHz) ||
            double.IsNaN(FftAreaStartHz) || double.IsInfinity(FftAreaStartHz))
            return false;

        int sourceCount = fftHistory.Count;
        if (sourceCount < FftMinSamples)
            return false;

        double[] relativeSeconds = new double[sourceCount];
        double[] intervals = new double[sourceCount - 1];
        int validIntervalCount = 0;

        long firstTimestampNs = fftHistory[0].TimestampNs;
        for (int i = 0; i < sourceCount; i++)
        {
            relativeSeconds[i] =
                ((double)fftHistory[i].TimestampNs - (double)firstTimestampNs) / 1000000000.0;

            if (i > 0)
            {
                double interval = relativeSeconds[i] - relativeSeconds[i - 1];
                if (interval > 0.0)
                {
                    intervals[validIntervalCount] = interval;
                    validIntervalCount++;
                }
            }
        }

        if (validIntervalCount == 0)
            return false;

        Array.Sort(intervals, 0, validIntervalCount);
        double medianInterval;
        if ((validIntervalCount % 2) == 1)
        {
            medianInterval = intervals[validIntervalCount / 2];
        }
        else
        {
            medianInterval =
                (intervals[(validIntervalCount / 2) - 1] +
                 intervals[validIntervalCount / 2]) / 2.0;
        }

        if (medianInterval <= 0.0 || double.IsNaN(medianInterval) ||
            double.IsInfinity(medianInterval))
            return false;

        double sampleRate = 1.0 / medianInterval;
        double duration = relativeSeconds[sourceCount - 1] - relativeSeconds[0];
        if (duration <= 0.0 || double.IsNaN(duration) || double.IsInfinity(duration))
            return false;

        // Math.Round uses midpoint-to-even by default, matching Python round().
        double roundedSampleCount = Math.Round(duration * sampleRate);
        if (double.IsNaN(roundedSampleCount) || double.IsInfinity(roundedSampleCount) ||
            roundedSampleCount > int.MaxValue - 1)
            return false;

        int sampleCount = (int)roundedSampleCount + 1;
        if (sampleCount < FftMinSamples)
            return false;

        double[] uniformTimes = new double[sampleCount];
        for (int i = 0; i < sampleCount; i++)
            uniformTimes[i] = duration * i / (sampleCount - 1);

        // np.hanning(N) is 0.5 - 0.5*cos(2*pi*n/(N-1)).
        double[] window = new double[sampleCount];
        double windowSum = 0.0;
        for (int i = 0; i < sampleCount; i++)
        {
            window[i] = 0.5 - 0.5 * Math.Cos(
                2.0 * Math.PI * i / (sampleCount - 1));
            windowSum += window[i];
        }

        if (windowSum == 0.0)
            return false;

        double upperFrequencyLimit = FftMaxFrequencyHz;
        for (int axis = 0; axis < 3; axis++)
        {
            double[] uniformSignal = InterpolateAxis(axis, relativeSeconds, uniformTimes);

            // Remove the DC component, then apply the Hann window.
            double mean = 0.0;
            for (int i = 0; i < sampleCount; i++)
                mean += uniformSignal[i];
            mean /= sampleCount;

            double[] windowedSignal = new double[sampleCount];
            for (int i = 0; i < sampleCount; i++)
                windowedSignal[i] = (uniformSignal[i] - mean) * window[i];

            double[] amplitude = CalculateSingleSidedSpectrum(
                windowedSignal, windowSum, sampleRate);
            if (amplitude == null || amplitude.Length < 2)
                return false;

            double highestFrequency = (amplitude.Length - 1) * sampleRate / sampleCount;
            double upperHz = Math.Min(upperFrequencyLimit, highestFrequency);

            double totalArea;
            double highBandArea;
            if (!TryIntegrateSpectrumArea(
                    amplitude, sampleRate, sampleCount, 0.0, upperHz, out totalArea) ||
                !TryIntegrateSpectrumArea(
                    amplitude, sampleRate, sampleCount,
                    FftAreaStartHz, upperHz, out highBandArea))
                return false;

            totalAreaSum += totalArea;
            highBandAreaSum += highBandArea;
        }

        return true;
    }


    // Linear interpolation equivalent to numpy.interp for monotonically
    // increasing sample timestamps.
    private double[] InterpolateAxis(
        int axis,
        double[] sourceTimes,
        double[] targetTimes)
    {
        double[] result = new double[targetTimes.Length];
        int rightIndex = 1;

        for (int i = 0; i < targetTimes.Length; i++)
        {
            double target = targetTimes[i];

            if (target <= sourceTimes[0])
            {
                result[i] = fftHistory[0].GetAxis(axis);
                continue;
            }

            if (target >= sourceTimes[sourceTimes.Length - 1])
            {
                result[i] = fftHistory[fftHistory.Count - 1].GetAxis(axis);
                continue;
            }

            while (rightIndex < sourceTimes.Length - 1 &&
                   sourceTimes[rightIndex] < target)
                rightIndex++;

            int leftIndex = rightIndex - 1;
            double span = sourceTimes[rightIndex] - sourceTimes[leftIndex];
            if (span <= 0.0)
            {
                result[i] = fftHistory[rightIndex].GetAxis(axis);
            }
            else
            {
                double fraction = (target - sourceTimes[leftIndex]) / span;
                double leftValue = fftHistory[leftIndex].GetAxis(axis);
                double rightValue = fftHistory[rightIndex].GetAxis(axis);
                result[i] = leftValue + (rightValue - leftValue) * fraction;
            }
        }

        return result;
    }


    // Compute the single-sided DFT amplitude spectrum. This direct DFT has the
    // same bins and amplitude scaling as numpy.fft.rfft; the 100 ms window is
    // short, so it avoids adding a third-party FFT dependency to this class.
    private double[] CalculateSingleSidedSpectrum(
        double[] windowedSignal,
        double windowSum,
        double sampleRate)
    {
        int sampleCount = windowedSignal.Length;
        int binCount = sampleCount / 2 + 1;
        double[] amplitude = new double[binCount];

        for (int k = 0; k < binCount; k++)
        {
            double angle = -2.0 * Math.PI * k / sampleCount;
            double stepCos = Math.Cos(angle);
            double stepSin = Math.Sin(angle);
            double phaseCos = 1.0;
            double phaseSin = 0.0;
            double real = 0.0;
            double imaginary = 0.0;

            // Use a recurrence so each DFT bin needs only one sin/cos pair.
            for (int n = 0; n < sampleCount; n++)
            {
                double value = windowedSignal[n];
                real += value * phaseCos;
                imaginary += value * phaseSin;

                double nextCos = phaseCos * stepCos - phaseSin * stepSin;
                double nextSin = phaseSin * stepCos + phaseCos * stepSin;
                phaseCos = nextCos;
                phaseSin = nextSin;
            }

            double magnitude = Math.Sqrt(real * real + imaginary * imaginary) / windowSum;
            if (k > 0 && ((sampleCount % 2) != 0 || k < binCount - 1))
                magnitude *= 2.0;

            amplitude[k] = magnitude;
        }

        return amplitude;
    }


    // Integrate the linearly interpolated amplitude spectrum with trapezoids,
    // including interpolated endpoints just like numpy.interp + numpy.trapz.
    private bool TryIntegrateSpectrumArea(
        double[] amplitude,
        double sampleRate,
        int sampleCount,
        double lowerHz,
        double upperHz,
        out double area)
    {
        area = 0.0;
        if (amplitude.Length < 2)
            return false;

        double frequencyStep = sampleRate / sampleCount;
        double highestFrequency = (amplitude.Length - 1) * frequencyStep;
        lowerHz = Math.Max(lowerHz, 0.0);
        upperHz = Math.Min(upperHz, highestFrequency);
        if (lowerHz >= upperHz)
            return false;

        double previousFrequency = lowerHz;
        double previousAmplitude = InterpolateAmplitude(
            amplitude, frequencyStep, lowerHz);

        int bin = (int)Math.Floor(lowerHz / frequencyStep) + 1;
        while (bin < amplitude.Length)
        {
            double frequency = bin * frequencyStep;
            if (frequency >= upperHz)
                break;

            double currentAmplitude = amplitude[bin];
            area += (frequency - previousFrequency) *
                    (previousAmplitude + currentAmplitude) / 2.0;
            previousFrequency = frequency;
            previousAmplitude = currentAmplitude;
            bin++;
        }

        double upperAmplitude = InterpolateAmplitude(
            amplitude, frequencyStep, upperHz);
        area += (upperHz - previousFrequency) *
                (previousAmplitude + upperAmplitude) / 2.0;

        return true;
    }


    private double InterpolateAmplitude(
        double[] amplitude,
        double frequencyStep,
        double frequency)
    {
        double position = frequency / frequencyStep;
        int leftIndex = (int)Math.Floor(position);

        if (leftIndex >= amplitude.Length - 1)
            return amplitude[amplitude.Length - 1];

        double fraction = position - leftIndex;
        return amplitude[leftIndex] +
               (amplitude[leftIndex + 1] - amplitude[leftIndex]) * fraction;
    }


    // Original derivative-based detector, retained as the secondary mode.
    private string DetectDerivativePeak()
    {
        if (history.Count < HISTORY_SIZE)
            return null;

        // Apply the original cooldown.
        if (cooldown > 0)
        {
            cooldown--;
            return null;
        }

        // Middle sample of the five-sample interval.
        int centerIndex = 2;
        DerivativeSample center = history[centerIndex];

        bool thresholdExceeded =
            Math.Abs(center.X) > Threshold ||
            Math.Abs(center.Y) > Threshold ||
            Math.Abs(center.Z) > Threshold;

        if (!thresholdExceeded)
            return null;

        // Find strongest peak across all axes and five samples.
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

        // Start cooldown even if no opposite peak is found.
        cooldown = COOLDOWN_SAMPLES;
        if (peakAxis == -1)
            return null;

        // Find strongest opposite-sign peak on the same axis.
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

        int negativePeakIndex =
            peakValue < 0 ? peakIndex : oppositePeakIndex;
        int positivePeakIndex =
            peakValue > 0 ? peakIndex : oppositePeakIndex;

        return ClassifyPeak(peakAxis, negativePeakIndex, positivePeakIndex);
    }


    // Classify detected peak according to axis and peak order.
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
