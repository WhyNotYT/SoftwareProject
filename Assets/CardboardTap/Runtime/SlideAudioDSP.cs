// SlideAudioDSP.cs - C# port of AudioDSP (pcm_general_v1 + v2/v3 stereo direction features).
using System;

internal static class SlideAudioDSP
{
    public const int ChunkSize = 1024;
    public const int PcmChunks = 16;
    public const int PcmSamples = PcmChunks * ChunkSize; // 16384

    const int Frame = 256;
    const int Hop = 128;
    const int MaxLag = 40;
    static readonly int[] Edges = { 1, 3, 6, 12, 24, 48, 128 };
    const int NBands = 6;

    static readonly double[] Hann256 = MakeHanning(Frame);
    static readonly double[] Hamming1024 = MakeHamming(ChunkSize);

    public static double[] LeftChunkFftMag(short[] left)
    {
        var buf = new double[ChunkSize];
        for (int i = 0; i < ChunkSize; i++) buf[i] = left[i] * Hamming1024[i];
        return RfftMag(buf);
    }

    /// <summary>Stage 1: pcm_general_v1 (30 features).</summary>
    public static void ExtractPcmGeneralFeatures(short[] pcm1d, double[] feats)
    {
        int len = Math.Min(pcm1d.Length, PcmSamples);
        var x = new double[len];
        double sum = 0.0;
        for (int i = 0; i < len; i++) sum += pcm1d[i];
        double mean = sum / len;
        for (int i = 0; i < len; i++) x[i] = pcm1d[i] - mean;

        int nf = (len - Frame) / Hop + 1; // 127
        var band = new double[nf, NBands];
        var tot = new double[nf];
        var valid = new bool[nf];
        var frms = new double[nf];

        var win = new double[Frame];
        int validCount = 0;
        for (int t = 0; t < nf; t++)
        {
            int start = t * Hop;
            bool any = false;
            double sqSum = 0.0;
            for (int i = 0; i < Frame; i++)
            {
                double v = x[start + i];
                if (v != 0.0) any = true;
                sqSum += v * v;
                win[i] = v * Hann256[i];
            }
            valid[t] = any;
            if (any) validCount++;
            frms[t] = Math.Sqrt(sqSum / Frame + 1e-9);

            double[] mag = RfftMag(win);
            double rowTot = 0.0;
            for (int b = 0; b < NBands; b++)
            {
                int lo = Edges[b], hi = Edges[b + 1];
                double bSum = 0.0;
                for (int k = lo; k < hi; k++) bSum += mag[k];
                double e = Math.Log(1.0 + bSum / (hi - lo));
                band[t, b] = e;
                rowTot += e;
            }
            tot[t] = rowTot;
        }

        int candLen = validCount > 0 ? validCount : nf;
        var cand = new int[candLen];
        var totValid = new double[candLen];
        int ci = 0;
        for (int t = 0; t < nf; t++)
        {
            if (validCount == 0 || valid[t])
            {
                cand[ci] = t;
                totValid[ci] = tot[t];
                ci++;
            }
        }
        Array.Sort(totValid, cand);
        int qk = Math.Max(6, candLen / 5);

        var @base = new double[NBands];
        var qBuf = new double[qk];
        for (int b = 0; b < NBands; b++)
        {
            for (int i = 0; i < qk; i++) qBuf[i] = band[cand[i], b];
            @base[b] = Median(qBuf);
        }

        var eb = new double[nf, NBands];
        var totEb = new double[nf];
        var loEb = new double[nf];
        var midEb = new double[nf];
        var hiEb = new double[nf];

        double amax = 0.0, hmax = 0.0;
        for (int t = 0; t < nf; t++)
        {
            double rTot = 0.0;
            for (int b = 0; b < NBands; b++)
            {
                double val = Math.Max(0.0, band[t, b] - @base[b]);
                eb[t, b] = val;
                rTot += val;
            }
            totEb[t] = rTot;
            loEb[t] = eb[t, 0] + eb[t, 1];
            midEb[t] = eb[t, 2] + eb[t, 3];
            hiEb[t] = eb[t, 3] + eb[t, 4] + eb[t, 5];
            if (rTot > amax) amax = rTot;
            if (hiEb[t] > hmax) hmax = hiEb[t];
        }

        var active = new bool[nf];
        int actCount = 0, actHiCount = 0;
        if (amax > 0.0)
        {
            double thr = 0.35 * amax;
            for (int t = 0; t < nf; t++)
                if (totEb[t] > thr) { active[t] = true; actCount++; }
        }
        if (hmax > 0.0)
        {
            double thr = 0.35 * hmax;
            for (int t = 0; t < nf; t++)
                if (hiEb[t] > thr) actHiCount++;
        }

        int[] actIdx;
        if (actCount == 0)
        {
            int bestT = 0;
            double bestV = totEb[0];
            for (int t = 1; t < nf; t++)
                if (totEb[t] > bestV) { bestV = totEb[t]; bestT = t; }
            actIdx = new[] { bestT };
        }
        else
        {
            actIdx = new int[actCount];
            int idx = 0;
            for (int t = 0; t < nf; t++)
                if (active[t]) actIdx[idx++] = t;
        }

        double logSum = 0.0, linSum = 0.0;
        for (int b = 0; b < 3; b++)
        {
            double s = 0.0;
            for (int i = 0; i < actIdx.Length; i++) s += eb[actIdx[i], 3 + b];
            double m = s / actIdx.Length;
            logSum += Math.Log(m + 1e-4);
            linSum += m;
        }
        double flatnessHi = Math.Exp(logSum / 3.0) / ((linSum / 3.0) + 1e-4);

        int s0 = actIdx[0] * Hop;
        int s1 = Math.Min(len, actIdx[actIdx.Length - 1] * Hop + Frame);
        int segLen = Math.Max(0, s1 - s0);
        double zcrRaw = 0.0, zcrDiff = 0.0;
        if (segLen > 2)
        {
            int zc = 0, zcd = 0;
            for (int i = 0; i < segLen - 1; i++)
            {
                if (x[s0 + i + 1] * x[s0 + i] < 0.0) zc++;
                if (i < segLen - 2)
                {
                    double d1 = x[s0 + i + 1] - x[s0 + i];
                    double d2 = x[s0 + i + 2] - x[s0 + i + 1];
                    if (d1 * d2 < 0.0) zcd++;
                }
            }
            zcrRaw = (double)zc / (segLen - 1);
            zcrDiff = (double)zcd / Math.Max(1, segLen - 2);
        }

        var qFrms = new double[qk];
        for (int i = 0; i < qk; i++) qFrms[i] = frms[cand[i]];
        double rmsJump = Math.Log(1.0 + MaxOf(frms)) - Math.Log(1.0 + Median(qFrms));

        double meanTotEb = MeanOf(totEb);
        double meanHiEb = MeanOf(hiEb);

        int fi = 0;
        for (int b = 0; b < NBands; b++)
        {
            double m = 0.0;
            for (int t = 0; t < nf; t++) if (eb[t, b] > m) m = eb[t, b];
            feats[fi++] = m;
        }
        for (int b = 0; b < NBands; b++)
        {
            double s = 0.0;
            for (int t = 0; t < nf; t++) s += eb[t, b];
            feats[fi++] = s / nf;
        }
        for (int b = 0; b < NBands; b++)
        {
            double s = 0.0;
            for (int i = 0; i < actIdx.Length; i++) s += eb[actIdx[i], b];
            feats[fi++] = s / actIdx.Length;
        }
        feats[fi++] = (double)actCount / nf;
        feats[fi++] = (double)actHiCount / nf;
        feats[fi++] = amax / (meanTotEb + 1e-6);
        feats[fi++] = hmax / (meanHiEb + 1e-6);
        feats[fi++] = StdOf(totEb, meanTotEb);
        feats[fi++] = StdOf(hiEb, meanHiEb);
        feats[fi++] = (hmax + 1e-3) / (MaxOf(loEb) + 1e-3);
        feats[fi++] = (hmax + 1e-3) / (MaxOf(midEb) + 1e-3);
        feats[fi++] = flatnessHi;
        feats[fi++] = zcrRaw;
        feats[fi++] = zcrDiff;
        feats[fi++] = rmsJump;

        for (int i = 0; i < feats.Length; i++)
            if (double.IsNaN(feats[i]) || double.IsInfinity(feats[i])) feats[i] = 0.0;
    }

    /// <summary>Stage 2: v3 / v2 direction features (supports both 35 and 37 outputs).</summary>
    public static void ExtractDirectionFeatures(short[] pcmL, short[] pcmR, int featureSetCode, double[] feats)
    {
        bool isV3 = featureSetCode != 2;
        int len = Math.Min(pcmL.Length, PcmSamples);
        var l = new double[len];
        var r = new double[len];

        double sumL = 0.0, sumR = 0.0;
        for (int i = 0; i < len; i++) { sumL += pcmL[i]; sumR += pcmR[i]; }
        double meanL = sumL / len, meanR = sumR / len;
        for (int i = 0; i < len; i++) { l[i] = pcmL[i] - meanL; r[i] = pcmR[i] - meanR; }

        int nf = (len - Frame) / Hop + 1;
        var band = new double[nf, NBands, 2];
        var valid = new bool[nf];
        var totL = new double[nf];
        var totR = new double[nf];
        var totAll = new double[nf];

        var winL = new double[Frame];
        var winR = new double[Frame];
        int validCount = 0;
        for (int t = 0; t < nf; t++)
        {
            int start = t * Hop;
            bool any = false;
            for (int i = 0; i < Frame; i++)
            {
                double vl = l[start + i], vr = r[start + i];
                if (vl != 0.0 || vr != 0.0) any = true;
                winL[i] = vl * Hann256[i];
                winR[i] = vr * Hann256[i];
            }
            valid[t] = any;
            if (any) validCount++;

            double[] magL = RfftMag(winL);
            double[] magR = RfftMag(winR);
            for (int b = 0; b < NBands; b++)
            {
                int lo = Edges[b], hi = Edges[b + 1];
                double sL = 0.0, sR = 0.0;
                for (int k = lo; k < hi; k++) { sL += magL[k]; sR += magR[k]; }
                int cnt = hi - lo;
                double eL = Math.Log(1.0 + sL / cnt);
                double eR = Math.Log(1.0 + sR / cnt);
                band[t, b, 0] = eL;
                band[t, b, 1] = eR;
                totL[t] += eL;
                totR[t] += eR;
            }
            totAll[t] = totL[t] + totR[t];
        }

        int candLen = validCount > 0 ? validCount : nf;
        var cand = new int[candLen];
        var totValid = new double[candLen];
        int ci = 0;
        for (int t = 0; t < nf; t++)
        {
            if (validCount == 0 || valid[t])
            {
                cand[ci] = t;
                totValid[ci] = totAll[t];
                ci++;
            }
        }
        Array.Sort(totValid, cand);
        int qk = Math.Max(6, candLen / 5);

        var @base = new double[NBands, 2];
        var baseTot = new double[2];
        var qBufL = new double[qk];
        var qBufR = new double[qk];
        for (int b = 0; b < NBands; b++)
        {
            for (int i = 0; i < qk; i++)
            {
                qBufL[i] = band[cand[i], b, 0];
                qBufR[i] = band[cand[i], b, 1];
            }
            @base[b, 0] = Median(qBufL);
            @base[b, 1] = Median(qBufR);
        }
        for (int i = 0; i < qk; i++) { qBufL[i] = totL[cand[i]]; qBufR[i] = totR[cand[i]]; }
        baseTot[0] = Median(qBufL);
        baseTot[1] = Median(qBufR);

        var rel = new double[nf, NBands];
        var relBroad = new double[nf];
        for (int t = 0; t < nf; t++)
        {
            for (int b = 0; b < NBands; b++)
                rel[t, b] = (band[t, b, 0] - band[t, b, 1]) - (@base[b, 0] - @base[b, 1]);
            relBroad[t] = (totL[t] - totR[t]) - (baseTot[0] - baseTot[1]);
        }

        var act = new double[nf];
        var aL = new double[nf];
        var aR = new double[nf];
        if (isV3)
        {
            for (int t = 0; t < nf; t++)
            {
                double sL = 0.0, sR = 0.0;
                for (int b = 2; b < NBands; b++)
                {
                    sL += Math.Max(0.0, band[t, b, 0] - @base[b, 0]);
                    sR += Math.Max(0.0, band[t, b, 1] - @base[b, 1]);
                }
                aL[t] = sL; aR[t] = sR; act[t] = sL + sR;
            }
        }
        else
        {
            var qTotAll = new double[qk];
            for (int i = 0; i < qk; i++) qTotAll[i] = totAll[cand[i]];
            double medAll = Median(qTotAll);
            for (int t = 0; t < nf; t++)
            {
                act[t] = totAll[t] - medAll;
                aL[t] = totL[t] - baseTot[0];
                aR[t] = totR[t] - baseTot[1];
            }
        }

        double amax = MaxOf(act);
        double thrFrac = isV3 ? 0.35 : 0.40;
        var active = new bool[nf];
        int activeCount = 0;
        if (amax > 0.0)
        {
            for (int t = 0; t < nf; t++)
                if (act[t] > thrFrac * amax) { active[t] = true; activeCount++; }
        }
        if (activeCount < 3)
        {
            var negAct = new double[nf];
            var allIdx = new int[nf];
            for (int t = 0; t < nf; t++) { negAct[t] = -act[t]; allIdx[t] = t; }
            Array.Sort(negAct, allIdx);
            for (int i = 0; i < Math.Min(3, nf); i++) active[allIdx[i]] = true;
            activeCount = 0;
            for (int t = 0; t < nf; t++) if (active[t]) activeCount++;
        }

        var idx = new int[activeCount];
        int ii = 0;
        for (int t = 0; t < nf; t++) if (active[t]) idx[ii++] = t;
        int kSlice = Math.Max(1, idx.Length / 3);

        int fi = 0;
        for (int b = 0; b < NBands; b++)
        {
            double fSum = 0.0, lSum = 0.0;
            for (int i = 0; i < kSlice; i++)
            {
                fSum += rel[idx[i], b];
                lSum += rel[idx[idx.Length - kSlice + i], b];
            }
            double fMean = fSum / kSlice;
            double lMean = lSum / kSlice;
            double slope = 0.0;
            if (idx.Length >= 3)
            {
                double mx = 0.0, my = 0.0;
                for (int i = 0; i < idx.Length; i++) { mx += idx[i]; my += rel[idx[i], b]; }
                mx /= idx.Length; my /= idx.Length;
                double num = 0.0, den = 0.0;
                for (int i = 0; i < idx.Length; i++)
                {
                    double dx = idx[i] - mx;
                    num += dx * (rel[idx[i], b] - my);
                    den += dx * dx;
                }
                if (den > 1e-12) slope = num / den;
            }
            feats[fi++] = fMean;
            feats[fi++] = lMean;
            feats[fi++] = lMean - fMean;
            feats[fi++] = slope;
        }

        double brMean = 0.0, fbSum = 0.0, lbSum = 0.0;
        for (int i = 0; i < idx.Length; i++) brMean += relBroad[idx[i]];
        brMean /= idx.Length;
        for (int i = 0; i < kSlice; i++)
        {
            fbSum += relBroad[idx[i]];
            lbSum += relBroad[idx[idx.Length - kSlice + i]];
        }
        feats[fi++] = brMean;
        feats[fi++] = fbSum / kSlice;
        feats[fi++] = lbSum / kSlice;
        feats[fi++] = (lbSum / kSlice) - (fbSum / kSlice);

        TimingStats(aL, out double onL, out double peakL, out double cenL);
        TimingStats(aR, out double onR, out double peakR, out double cenR);
        feats[fi++] = (onL - onR) / nf;
        feats[fi++] = (peakL - peakR) / nf;
        feats[fi++] = (cenL - cenR) / nf;

        int s0 = idx[0] * Hop;
        int s1 = Math.Min(len, idx[idx.Length - 1] * Hop + Frame);
        int segLen = Math.Min(8192, s1 - s0);
        double lag = 0.0, cp = 0.0, cz = 0.0;
        if (segLen > 4 * MaxLag + (isV3 ? 1 : 0))
        {
            double[] a, b;
            if (isV3)
            {
                a = new double[segLen - 1];
                b = new double[segLen - 1];
                for (int i = 0; i < segLen - 1; i++)
                {
                    a[i] = l[s0 + i + 1] - l[s0 + i];
                    b[i] = r[s0 + i + 1] - r[s0 + i];
                }
            }
            else
            {
                a = new double[segLen];
                b = new double[segLen];
                Array.Copy(l, s0, a, 0, segLen);
                Array.Copy(r, s0, b, 0, segLen);
            }
            XcorrBest(a, b, out lag, out cp, out cz);
        }
        feats[fi++] = lag;
        feats[fi++] = cp;
        feats[fi++] = cz;
        feats[fi++] = (double)idx.Length / nf;

        if (feats.Length >= 37)
        {
            feats[fi++] = isV3 ? MaxOf(aL) : MaxOf(totL);
            feats[fi++] = isV3 ? MaxOf(aR) : MaxOf(totR);
        }

        for (int i = 0; i < feats.Length; i++)
            if (double.IsNaN(feats[i]) || double.IsInfinity(feats[i])) feats[i] = 0.0;
    }

    static void TimingStats(double[] a, out double on, out double peak, out double cen)
    {
        double maxV = MaxOf(a);
        double thr = 0.5 * Math.Max(maxV, 1e-6);
        int onI = 0, peakI = 0;
        for (int t = 0; t < a.Length; t++)
            if (a[t] > thr) { onI = t; break; }

        double best = a[0];
        for (int t = 1; t < a.Length; t++)
            if (a[t] > best) { best = a[t]; peakI = t; }

        double wSum = 0.0, wtSum = 0.0;
        for (int t = 0; t < a.Length; t++)
        {
            double w = Math.Max(0.0, a[t]);
            wSum += w;
            wtSum += w * t;
        }
        on = onI;
        peak = peakI;
        cen = wtSum / (wSum + 1e-9);
    }

    static void XcorrBest(double[] a, double[] b, out double bestLag, out double bestC, out double zeroC)
    {
        int m = a.Length;
        double ma = 0.0, mb = 0.0;
        for (int i = 0; i < m; i++) { ma += a[i]; mb += b[i]; }
        ma /= m; mb /= m;
        double na = 0.0, nb = 0.0;
        for (int i = 0; i < m; i++)
        {
            a[i] -= ma; b[i] -= mb;
            na += a[i] * a[i]; nb += b[i] * b[i];
        }
        double norm = Math.Sqrt(na) * Math.Sqrt(nb) + 1e-9;
        int bLag = 0;
        double bC = -2.0, zC = 0.0;
        for (int lag = -MaxLag; lag <= MaxLag; lag++)
        {
            double dot = 0.0;
            if (lag >= 0)
            {
                for (int i = 0; i < m - lag; i++) dot += a[lag + i] * b[i];
            }
            else
            {
                for (int i = 0; i < m + lag; i++) dot += a[i] * b[-lag + i];
            }
            double c = dot / norm;
            if (lag == 0) zC = c;
            if (c > bC) { bC = c; bLag = lag; }
        }
        bestLag = bLag;
        bestC = bC;
        zeroC = zC;
    }

    static double[] RfftMag(double[] realInput)
    {
        int n = realInput.Length;
        var re = new double[n];
        Array.Copy(realInput, re, n);
        var im = new double[n];

        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { double tr = re[i]; re[i] = re[j]; re[j] = tr; }
        }
        for (int len = 2; len <= n; len <<= 1)
        {
            double ang = -2.0 * Math.PI / len;
            double wLenRe = Math.Cos(ang), wLenIm = Math.Sin(ang);
            int half = len >> 1;
            for (int i = 0; i < n; i += len)
            {
                double wRe = 1.0, wIm = 0.0;
                for (int j = 0; j < half; j++)
                {
                    int u = i + j, v = u + half;
                    double uRe = re[u], uIm = im[u];
                    double vRe = re[v] * wRe - im[v] * wIm;
                    double vIm = re[v] * wIm + im[v] * wRe;
                    re[u] = uRe + vRe; im[u] = uIm + vIm;
                    re[v] = uRe - vRe; im[v] = uIm - vIm;
                    double nextWRe = wRe * wLenRe - wIm * wLenIm;
                    wIm = wRe * wLenIm + wIm * wLenRe;
                    wRe = nextWRe;
                }
            }
        }
        int bins = n / 2 + 1;
        var mag = new double[bins];
        for (int k = 0; k < bins; k++) mag[k] = Math.Sqrt(re[k] * re[k] + im[k] * im[k]);
        return mag;
    }

    static double Median(double[] vals)
    {
        var copy = (double[])vals.Clone();
        Array.Sort(copy);
        int m = copy.Length;
        return ((m & 1) == 1) ? copy[m / 2] : 0.5 * (copy[m / 2 - 1] + copy[m / 2]);
    }

    static double MeanOf(double[] a)
    {
        double s = 0.0;
        for (int i = 0; i < a.Length; i++) s += a[i];
        return s / a.Length;
    }

    static double MaxOf(double[] a)
    {
        double m = double.NegativeInfinity;
        for (int i = 0; i < a.Length; i++) if (a[i] > m) m = a[i];
        return m;
    }

    static double StdOf(double[] a, double mean)
    {
        double var = 0.0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - mean; var += d * d; }
        return Math.Sqrt(var / a.Length);
    }

    static double[] MakeHamming(int n)
    {
        var w = new double[n];
        for (int i = 0; i < n; i++) w[i] = 0.54 - 0.46 * Math.Cos(2.0 * Math.PI * i / (n - 1));
        return w;
    }

    static double[] MakeHanning(int n)
    {
        var w = new double[n];
        for (int i = 0; i < n; i++) w[i] = 0.5 * (1.0 - Math.Cos(2.0 * Math.PI * i / (n - 1)));
        return w;
    }
}