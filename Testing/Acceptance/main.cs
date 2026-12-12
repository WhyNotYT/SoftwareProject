using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;

namespace CardboardTapAcceptance
{
    internal static class Program
    {
        // Mirrors CardboardTap defaults
        const float TapThreshold = 0.8f;
        const float CooldownSeconds = 0.3f;
        const float PostImpactSeconds = 0.05f;
        const float AccelToG = 1f / 9.80665f;

        const float SlideThreshold = 0.70f;
        const float SlideDirectionThreshold = 0.55f;
        const float SlideCooldownSeconds = 1.6f;

        const int BufferSize = 512;
        const int BufferMask = BufferSize - 1;
        const int ImuChannels = 6;

        sealed class SensorBuffer
        {
            public readonly long[] Timestamp = new long[BufferSize];
            public readonly float[] Values = new float[BufferSize * ImuChannels];
            public int Head;
            public int Count;
            public long Total;

            public void Clear()
            {
                Head = 0;
                Count = 0;
                Total = 0;
            }

            public void Push(long ts, float x, float y, float z)
            {
                Timestamp[Head] = ts;
                Values[Head * ImuChannels] = x;
                Values[Head * ImuChannels + 1] = y;
                Values[Head * ImuChannels + 2] = z;
                Head = (Head + 1) & BufferMask;
                if (Count < BufferSize) Count++;
                Total++;
            }
        }

        struct ImuSample
        {
            public long TimestampNs;
            public bool IsAccel; // true = accel, false = gyro
            public float X, Y, Z;
        }

        struct ImuDatasetItem
        {
            public string Path;
            public string TrueTapClass; // "none", "Left", "Right", "Top", "Bottom", "Front"
            public bool IsTap;          // true for front/up/down/left/right; false for Slide & rejects
        }

        struct WavDatasetItem
        {
            public string Path;
            public bool IsSlide;
        }

        sealed class TeeTextWriter : TextWriter
        {
            readonly TextWriter a;
            readonly TextWriter b;
            public TeeTextWriter(TextWriter a, TextWriter b) { this.a = a; this.b = b; }
            public override System.Text.Encoding Encoding => a.Encoding;
            public override void Write(char value) { a.Write(value); b.Write(value); }
            public override void Write(string value) { a.Write(value); b.Write(value); }
            public override void WriteLine(string value) { a.WriteLine(value); b.WriteLine(value); }
            public override void Flush() { a.Flush(); b.Flush(); }
        }

        static int Main(string[] args)
        {
            string repoRoot = FindRepoRoot();
            if (repoRoot == null)
            {
                Console.Error.WriteLine("Could not locate SoftwareProject root (Assets/CardboardTap/Resources).");
                return 1;
            }

            string outPath = args.Length > 0
                ? Path.GetFullPath(args[0])
                : Path.Combine(repoRoot, "Testing", "Acceptance", "results.txt");
            Directory.CreateDirectory(Path.GetDirectoryName(outPath));

            var origOut = Console.Out;
            using (var fileWriter = new StreamWriter(outPath, false, System.Text.Encoding.UTF8))
            using (var tee = new TeeTextWriter(origOut, fileWriter))
            {
                Console.SetOut(tee);
                try
                {
                    string resDir = Path.Combine(repoRoot, "Assets", "CardboardTap", "Resources");
                    string aiDir = Path.Combine(repoRoot, "AI");

                    var tapNet = new TapNet(File.ReadAllBytes(Path.Combine(resDir, "tapnet_v13.bytes")));
                    var slideGeneral = new SlideForest(File.ReadAllBytes(Path.Combine(resDir, "slide_general.bytes")));
                    var slideDirection = new SlideForest(File.ReadAllBytes(Path.Combine(resDir, "slide_direction.bytes")));

                    var imuItems = LoadImuDataset(aiDir);
                    var wavItems = LoadWavDataset(aiDir);

                    Console.WriteLine($"Repo root : {repoRoot}");
                    Console.WriteLine($"Output    : {outPath}");
                    Console.WriteLine($"IMU files : {imuItems.Count} (taps + Slide + Mark/rejects)");
                    Console.WriteLine($"WAV files : {wavItems.Count} (Slide + taps)");
                    Console.WriteLine();

                    RunTapAlgoOnly(imuItems);
                    RunTapAlgoPlusAi(imuItems, tapNet);
                    RunSlideAlgoOnly(wavItems, slideGeneral);
                    RunSlideAlgoPlusAi(wavItems, slideGeneral, slideDirection);
                }
                finally
                {
                    tee.Flush();
                    Console.SetOut(origOut);
                }
            }

            return 0;
        }

        static string FindRepoRoot()
        {
            string[] starts = { Directory.GetCurrentDirectory(), AppDomain.CurrentDomain.BaseDirectory };
            foreach (string start in starts)
            {
                string dir = start;
                for (int i = 0; i < 6 && !string.IsNullOrEmpty(dir); i++)
                {
                    if (File.Exists(Path.Combine(dir, "Assets", "CardboardTap", "Resources", "tapnet_v13.bytes")))
                        return dir;
                    string sub = Path.Combine(dir, "SoftwareProject");
                    if (File.Exists(Path.Combine(sub, "Assets", "CardboardTap", "Resources", "tapnet_v13.bytes")))
                        return sub;
                    dir = Directory.GetParent(dir)?.FullName;
                }
            }
            return null;
        }

        static List<ImuDatasetItem> LoadImuDataset(string aiDir)
        {
            var list = new List<ImuDatasetItem>();
            var tapFolders = new[]
            {
                Tuple.Create("front", "Front", true),
                Tuple.Create("up", "Top", true),
                Tuple.Create("down", "Bottom", true),
                Tuple.Create("left", "Left", true),
                Tuple.Create("right", "Right", true),
                Tuple.Create("Slide", "none", false),
            };

            foreach (var entry in tapFolders)
            {
                string folder = entry.Item1;
                string cls = entry.Item2;
                bool isTap = entry.Item3;
                string full = Path.Combine(aiDir, folder);
                if (!Directory.Exists(full)) continue;
                foreach (var f in Directory.GetFiles(full, "*.csv").OrderBy(x => x))
                    list.Add(new ImuDatasetItem { Path = f, TrueTapClass = cls, IsTap = isTap });
            }

            string rejectsDir = Path.Combine(aiDir, "Mark", "rejects");
            if (Directory.Exists(rejectsDir))
            {
                foreach (var f in Directory.GetFiles(rejectsDir, "*.csv", SearchOption.AllDirectories).OrderBy(x => x))
                    list.Add(new ImuDatasetItem { Path = f, TrueTapClass = "none", IsTap = false });
            }

            return list;
        }

        static List<WavDatasetItem> LoadWavDataset(string aiDir)
        {
            var list = new List<WavDatasetItem>();
            var folders = new[]
            {
                Tuple.Create("Slide", true),
                Tuple.Create("front", false),
                Tuple.Create("up", false),
                Tuple.Create("down", false),
                Tuple.Create("left", false),
                Tuple.Create("right", false),
            };

            foreach (var entry in folders)
            {
                string folder = entry.Item1;
                bool isSlide = entry.Item2;
                string full = Path.Combine(aiDir, folder);
                if (!Directory.Exists(full)) continue;
                foreach (var f in Directory.GetFiles(full, "*.wav").OrderBy(x => x))
                    list.Add(new WavDatasetItem { Path = f, IsSlide = isSlide });
            }

            return list;
        }

        static List<ImuSample> ReadImuCsv(string path)
        {
            var samples = new List<ImuSample>(4096);
            using (var sr = new StreamReader(path))
            {
                sr.ReadLine(); // skip header
                string line;
                while ((line = sr.ReadLine()) != null)
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    var parts = line.Split(',');
                    if (parts.Length < 5) continue;
                    string sensor = parts[1].Trim();
                    bool isAccel;
                    if (sensor == "accel") isAccel = true;
                    else if (sensor == "gyro") isAccel = false;
                    else continue;

                    long ts = long.Parse(parts[0], CultureInfo.InvariantCulture);
                    float x = float.Parse(parts[2], CultureInfo.InvariantCulture);
                    float y = float.Parse(parts[3], CultureInfo.InvariantCulture);
                    float z = float.Parse(parts[4], CultureInfo.InvariantCulture);
                    samples.Add(new ImuSample { TimestampNs = ts, IsAccel = isAccel, X = x, Y = y, Z = z });
                }
            }
            return samples;
        }

        static PeakDetector CreateDetector()
        {
            return new PeakDetector
            {
                Mode = PeakDetectionMode.Fft,
                Threshold = 350.0,
                FftWindowSeconds = 0.1,
                FftMinSamples = 8,
                FftMaxFrequencyHz = 200.0,
                FftAreaStartHz = 50.0,
                FftTapAreaSumThreshold = 20.0,
                FftTapAreaRatioThreshold = 20.0
            };
        }

        // ============================================================
        // 1. Tap Algo Only (PeakDetector FFT)
        // ============================================================
        static void RunTapAlgoOnly(List<ImuDatasetItem> items)
        {
            string[] labels = { "Non-Tap", "Tap" };
            int[,] cm = new int[2, 2];

            var parsed = items.Select(it => Tuple.Create(it, ReadImuCsv(it.Path))).ToList();
            long totalAccelSamples = 0;

            var sw = Stopwatch.StartNew();
            foreach (var entry in parsed)
            {
                var item = entry.Item1;
                var samples = entry.Item2;
                var detector = CreateDetector();
                bool triggered = false;
                for (int i = 0; i < samples.Count; i++)
                {
                    if (!samples[i].IsAccel) continue;
                    totalAccelSamples++;
                    var pt = new SensorDataPoint(samples[i].TimestampNs, samples[i].X, samples[i].Y, samples[i].Z);
                    if (detector.ProcessDataPoint(pt) != null)
                        triggered = true;
                }

                int r = item.IsTap ? 1 : 0;
                int c = triggered ? 1 : 0;
                cm[r, c]++;
            }
            sw.Stop();

            Console.WriteLine("============================================================");
            Console.WriteLine("1) ALGO (Tap PeakDetector FFT only)");
            Console.WriteLine("============================================================");
            PrintConfusionMatrix(labels, labels, cm);
            PrintBinaryTpTnFpFn("Tap", cm, 1);
            Console.WriteLine($"Total time   : {sw.Elapsed.TotalMilliseconds:F2} ms across {items.Count} files ({totalAccelSamples} accel samples)");
            Console.WriteLine($"Latency/file : {sw.Elapsed.TotalMilliseconds / items.Count:F3} ms | Latency/sample: {sw.Elapsed.TotalMilliseconds * 1000.0 / totalAccelSamples:F2} us");
            Console.WriteLine();
        }

        // ============================================================
        // 2. Tap Algo + AI (PeakDetector + Zero-Order-Hold + TapNet v13)
        // ============================================================
        static void RunTapAlgoPlusAi(List<ImuDatasetItem> items, TapNet net)
        {
            string[] classes = { "none", "Left", "Right", "Top", "Bottom", "Front" };
            int[,] cm = new int[6, 6];

            var parsed = items.Select(it => Tuple.Create(it, ReadImuCsv(it.Path))).ToList();
            float[] window = new float[(net.W + 1) * ImuChannels];
            var accelBuf = new SensorBuffer();
            var gyroBuf = new SensorBuffer();

            long algoTicks = 0;
            long aiTicks = 0;
            int forwardCalls = 0;

            var totalSw = Stopwatch.StartNew();
            foreach (var entry in parsed)
            {
                var item = entry.Item1;
                var samples = entry.Item2;
                accelBuf.Clear();
                gyroBuf.Clear();
                var detector = CreateDetector();

                long t0 = 0, t1 = 0, t2 = 0;
                int history = 0;
                long lastImpactNs = long.MinValue / 4;
                bool pending = false;
                long pendingEndNs = 0;
                long newestAccel = long.MinValue, newestGyro = long.MinValue;

                int bestPredClass = 0;
                float bestPredConf = -1f;

                for (int i = 0; i < samples.Count; i++)
                {
                    var s = samples[i];
                    if (s.IsAccel)
                    {
                        accelBuf.Push(s.TimestampNs, s.X, s.Y, s.Z);
                        newestAccel = s.TimestampNs;

                        t2 = t1; t1 = t0; t0 = s.TimestampNs;
                        if (history < 3) history++;

                        long a0 = Stopwatch.GetTimestamp();
                        var pt = new SensorDataPoint(s.TimestampNs, s.X, s.Y, s.Z);
                        bool hit = detector.ProcessDataPoint(pt) != null;
                        algoTicks += Stopwatch.GetTimestamp() - a0;

                        if (hit)
                        {
                            long impact = history >= 3 ? t2 : s.TimestampNs;
                            long cooldownNs = (long)(CooldownSeconds * 1e9);
                            if (!pending && impact - lastImpactNs >= cooldownNs)
                            {
                                pending = true;
                                pendingEndNs = impact + (long)(PostImpactSeconds * 1e9);
                                lastImpactNs = impact;
                            }
                        }
                    }
                    else
                    {
                        gyroBuf.Push(s.TimestampNs, s.X, s.Y, s.Z);
                        newestGyro = s.TimestampNs;
                    }

                    if (pending && Math.Min(newestAccel, newestGyro) >= pendingEndNs)
                    {
                        ClassifyWindow(accelBuf, gyroBuf, pendingEndNs, net, window, ref aiTicks, ref forwardCalls, ref bestPredClass, ref bestPredConf);
                        pending = false;
                    }
                }

                // Flush if a trigger occurred near EOF (e.g. short 100ms reject clips)
                if (pending && accelBuf.Count > 0 && gyroBuf.Count > 0)
                {
                    long endNs = Math.Min(pendingEndNs, Math.Min(newestAccel, newestGyro));
                    ClassifyWindow(accelBuf, gyroBuf, endNs, net, window, ref aiTicks, ref forwardCalls, ref bestPredClass, ref bestPredConf);
                }

                int trueIdx = Array.IndexOf(classes, item.TrueTapClass);
                cm[trueIdx, bestPredClass]++;
            }
            totalSw.Stop();

            double algoMs = algoTicks * 1000.0 / Stopwatch.Frequency;
            double aiMs = aiTicks * 1000.0 / Stopwatch.Frequency;

            Console.WriteLine("============================================================");
            Console.WriteLine("2) ALGO + AI (PeakDetector FFT + TapNet v13)");
            Console.WriteLine("============================================================");
            PrintConfusionMatrix(classes, classes, cm);
            PrintMultiClassTpTnFpFn(classes, cm);
            Console.WriteLine($"Total time   : {totalSw.Elapsed.TotalMilliseconds:F2} ms across {items.Count} files ({forwardCalls} TapNet windows)");
            Console.WriteLine($"PeakDetector : {algoMs:F2} ms | TapNet.Forward: {aiMs:F2} ms ({(forwardCalls > 0 ? aiMs / forwardCalls : 0):F3} ms/window)");
            Console.WriteLine($"Latency/file : {totalSw.Elapsed.TotalMilliseconds / items.Count:F3} ms");
            Console.WriteLine();
        }

        static void ClassifyWindow(
            SensorBuffer accelBuf, SensorBuffer gyroBuf, long endNs,
            TapNet net, float[] window,
            ref long aiTicks, ref int forwardCalls,
            ref int bestPredClass, ref float bestPredConf)
        {
            long tStart = Stopwatch.GetTimestamp();
            Extract(accelBuf, endNs, net.Fs, net.W + 1, window, 0, AccelToG);
            Extract(gyroBuf, endNs, net.Fs, net.W + 1, window, 3, 1f);
            float[] probs = net.Forward(window);
            aiTicks += Stopwatch.GetTimestamp() - tStart;
            forwardCalls++;

            int best = 0;
            for (int c = 1; c < probs.Length; c++)
                if (probs[c] > probs[best]) best = c;

            if (best >= 1 && probs[best] >= TapThreshold && probs[best] > bestPredConf)
            {
                bestPredClass = best;
                bestPredConf = probs[best];
            }
        }

        static void Extract(SensorBuffer buffer, long endNs, int fs, int count, float[] destination, int offset, float scale)
        {
            int index = (buffer.Head - 1) & BufferMask;
            int position = 0;
            int available = buffer.Count;

            for (int k = count - 1; k >= 0; k--)
            {
                long gridTime = endNs - (long)Math.Round((count - 1 - k) * 1e9 / fs);
                while (position < available - 1 && buffer.Timestamp[index] > gridTime)
                {
                    index = (index - 1) & BufferMask;
                    position++;
                }

                int destinationIndex = k * ImuChannels + offset;
                int sourceIndex = index * ImuChannels;
                destination[destinationIndex] = buffer.Values[sourceIndex] * scale;
                destination[destinationIndex + 1] = buffer.Values[sourceIndex + 1] * scale;
                destination[destinationIndex + 2] = buffer.Values[sourceIndex + 2] * scale;
            }
        }

        // ============================================================
        // WAV Loader (16-bit stereo PCM -> 16 kHz L/R)
        // ============================================================
        static Tuple<short[], short[]> LoadWavAs16kStereo(string path)
        {
            byte[] bytes = File.ReadAllBytes(path);
            int pos = 12;
            int sampleRate = 16000;
            int channels = 2;
            int bitsPerSample = 16;
            int dataStart = -1;
            int dataSize = 0;

            while (pos + 8 <= bytes.Length)
            {
                string chunkId = System.Text.Encoding.ASCII.GetString(bytes, pos, 4);
                int chunkSize = BitConverter.ToInt32(bytes, pos + 4);
                pos += 8;
                if (chunkId == "fmt ")
                {
                    channels = BitConverter.ToInt16(bytes, pos + 2);
                    sampleRate = BitConverter.ToInt32(bytes, pos + 4);
                    bitsPerSample = BitConverter.ToInt16(bytes, pos + 14);
                }
                else if (chunkId == "data")
                {
                    dataStart = pos;
                    dataSize = Math.Min(chunkSize, bytes.Length - pos);
                    break;
                }
                pos += chunkSize + (chunkSize & 1);
            }

            if (dataStart < 0 || channels < 2 || bitsPerSample != 16)
                throw new Exception($"Unsupported WAV format in {path} (ch={channels}, bits={bitsPerSample})");

            int frameBytes = channels * 2;
            int totalFrames = dataSize / frameBytes;
            int step = Math.Max(1, sampleRate / 16000);
            int outFrames = totalFrames / step;

            var left = new short[outFrames];
            var right = new short[outFrames];
            for (int i = 0; i < outFrames; i++)
            {
                int off = dataStart + (i * step) * frameBytes;
                left[i] = BitConverter.ToInt16(bytes, off);
                right[i] = BitConverter.ToInt16(bytes, off + 2);
            }
            return Tuple.Create(left, right);
        }

        // ============================================================
        // 3. Slide Algo Only (Stage 1: SlideAudioDSP + slide_general)
        // ============================================================
        static void RunSlideAlgoOnly(List<WavDatasetItem> items, SlideForest slideGeneral)
        {
            string[] labels = { "Non-Slide", "Slide" };
            int[,] cm = new int[2, 2];

            var loaded = items.Select(it => Tuple.Create(it, LoadWavAs16kStereo(it.Path))).ToList();
            int pcmChunks = SlideAudioDSP.PcmChunks;
            int slideClassIdx = slideGeneral.IndexOfClass(1);

            var snapL = new short[pcmChunks * SlideAudioDSP.ChunkSize];
            var snapR = new short[pcmChunks * SlideAudioDSP.ChunkSize];
            var featL = new double[slideGeneral.NFeatures];
            var featR = new double[slideGeneral.NFeatures];
            var probsL = new double[slideGeneral.Classes.Length];
            var probsR = new double[slideGeneral.Classes.Length];

            int totalWindows = 0;
            var sw = Stopwatch.StartNew();

            foreach (var entry in loaded)
            {
                var item = entry.Item1;
                var left = entry.Item2.Item1;
                var right = entry.Item2.Item2;
                int nChunks = left.Length / SlideAudioDSP.ChunkSize;
                int cooldown = 0;
                bool triggered = false;

                for (int c = 0; c < nChunks; c++)
                {
                    if (cooldown > 0) { cooldown--; continue; }
                    if (c + 1 < pcmChunks) continue;

                    int startSample = (c + 1 - pcmChunks) * SlideAudioDSP.ChunkSize;
                    Array.Copy(left, startSample, snapL, 0, snapL.Length);
                    Array.Copy(right, startSample, snapR, 0, snapR.Length);

                    SlideAudioDSP.ExtractPcmGeneralFeatures(snapL, featL);
                    SlideAudioDSP.ExtractPcmGeneralFeatures(snapR, featR);
                    slideGeneral.PredictProba(featL, probsL);
                    slideGeneral.PredictProba(featR, probsR);
                    totalWindows++;

                    float pSlide = (float)Math.Max(probsL[slideClassIdx], probsR[slideClassIdx]);
                    if (pSlide > SlideThreshold)
                    {
                        triggered = true;
                        cooldown = Math.Max(pcmChunks, (int)Math.Round(SlideCooldownSeconds / (1024.0 / 16000.0)));
                    }
                }

                int r = item.IsSlide ? 1 : 0;
                int col = triggered ? 1 : 0;
                cm[r, col]++;
            }
            sw.Stop();

            Console.WriteLine("============================================================");
            Console.WriteLine("3) ALGO SLIDE (Stage 1: SlideAudioDSP + slide_general)");
            Console.WriteLine("============================================================");
            PrintConfusionMatrix(labels, labels, cm);
            PrintBinaryTpTnFpFn("Slide", cm, 1);
            Console.WriteLine($"Total time   : {sw.Elapsed.TotalMilliseconds:F2} ms across {items.Count} files ({totalWindows} 1s windows)");
            Console.WriteLine($"Latency/file : {sw.Elapsed.TotalMilliseconds / items.Count:F3} ms | Latency/window: {sw.Elapsed.TotalMilliseconds / Math.Max(1, totalWindows):F3} ms");
            Console.WriteLine();
        }

        // ============================================================
        // 4. Slide Algo + AI Slide (Stage 1 + Stage 2: slide_direction)
        // ============================================================
        static void RunSlideAlgoPlusAi(List<WavDatasetItem> items, SlideForest slideGeneral, SlideForest slideDirection)
        {
            string[] trueLabels = { "Non-Slide", "Slide" };
            string[] predLabels = { "None", "RightToLeft", "LeftToRight", "Unsure" };
            int[,] cm = new int[2, 4];

            var loaded = items.Select(it => Tuple.Create(it, LoadWavAs16kStereo(it.Path))).ToList();
            int pcmChunks = slideDirection.NChunks > 0 ? slideDirection.NChunks : SlideAudioDSP.PcmChunks;
            int slideClassIdx = slideGeneral.IndexOfClass(1);

            var snapL = new short[pcmChunks * SlideAudioDSP.ChunkSize];
            var snapR = new short[pcmChunks * SlideAudioDSP.ChunkSize];
            var featL = new double[slideGeneral.NFeatures];
            var featR = new double[slideGeneral.NFeatures];
            var probsL = new double[slideGeneral.Classes.Length];
            var probsR = new double[slideGeneral.Classes.Length];
            var dirFeat = new double[slideDirection.NFeatures];
            var dirProbs = new double[slideDirection.Classes.Length];

            int stage1Windows = 0;
            int stage2Calls = 0;
            long stage2Ticks = 0;
            var sw = Stopwatch.StartNew();

            foreach (var entry in loaded)
            {
                var item = entry.Item1;
                var left = entry.Item2.Item1;
                var right = entry.Item2.Item2;
                int nChunks = left.Length / SlideAudioDSP.ChunkSize;
                int cooldown = 0;
                int predCol = 0; // 0 = None, 1 = R->L, 2 = L->R, 3 = Unsure
                float bestSlideConf = -1f;

                for (int c = 0; c < nChunks; c++)
                {
                    if (cooldown > 0) { cooldown--; continue; }
                    if (c + 1 < pcmChunks) continue;

                    int startSample = (c + 1 - pcmChunks) * SlideAudioDSP.ChunkSize;
                    Array.Copy(left, startSample, snapL, 0, snapL.Length);
                    Array.Copy(right, startSample, snapR, 0, snapR.Length);

                    SlideAudioDSP.ExtractPcmGeneralFeatures(snapL, featL);
                    SlideAudioDSP.ExtractPcmGeneralFeatures(snapR, featR);
                    slideGeneral.PredictProba(featL, probsL);
                    slideGeneral.PredictProba(featR, probsR);
                    stage1Windows++;

                    float pSlide = (float)Math.Max(probsL[slideClassIdx], probsR[slideClassIdx]);
                    if (pSlide > SlideThreshold)
                    {
                        cooldown = Math.Max(pcmChunks, (int)Math.Round(SlideCooldownSeconds / (1024.0 / 16000.0)));

                        long t2 = Stopwatch.GetTimestamp();
                        SlideAudioDSP.ExtractDirectionFeatures(snapL, snapR, slideDirection.FeatureSetCode, dirFeat);
                        slideDirection.PredictProba(dirFeat, dirProbs);
                        stage2Ticks += Stopwatch.GetTimestamp() - t2;
                        stage2Calls++;

                        int best = 0;
                        for (int k = 1; k < dirProbs.Length; k++)
                            if (dirProbs[k] > dirProbs[best]) best = k;

                        int dirClass = slideDirection.Classes[best];
                        float dConf = (float)dirProbs[best];

                        if (pSlide > bestSlideConf)
                        {
                            bestSlideConf = pSlide;
                            if (dConf >= SlideDirectionThreshold)
                                predCol = (dirClass == 1) ? 1 : 2;
                            else
                                predCol = 3;
                        }
                    }
                }

                int r = item.IsSlide ? 1 : 0;
                cm[r, predCol]++;
            }
            sw.Stop();

            double stage2Ms = stage2Ticks * 1000.0 / Stopwatch.Frequency;

            Console.WriteLine("============================================================");
            Console.WriteLine("4) ALGO SLIDE + AI SLIDE (Stage 1 + Stage 2: slide_direction)");
            Console.WriteLine("============================================================");
            PrintConfusionMatrix(trueLabels, predLabels, cm);
            // Collapse Stage-2 predictions (RightToLeft, LeftToRight, Unsure) into "Slide" vs "None"
            int[,] binCm = new int[2, 2];
            binCm[0, 0] = cm[0, 0];
            binCm[0, 1] = cm[0, 1] + cm[0, 2] + cm[0, 3];
            binCm[1, 0] = cm[1, 0];
            binCm[1, 1] = cm[1, 1] + cm[1, 2] + cm[1, 3];
            PrintBinaryTpTnFpFn("Slide (any dir)", binCm, 1);
            Console.WriteLine($"Total time   : {sw.Elapsed.TotalMilliseconds:F2} ms across {items.Count} files ({stage1Windows} Stage-1 windows, {stage2Calls} Stage-2 calls)");
            Console.WriteLine($"Stage-2 time : {stage2Ms:F2} ms ({(stage2Calls > 0 ? stage2Ms / stage2Calls : 0):F3} ms/call)");
            Console.WriteLine($"Latency/file : {sw.Elapsed.TotalMilliseconds / items.Count:F3} ms");
            Console.WriteLine();
        }

        static void PrintConfusionMatrix(string[] rowLabels, string[] colLabels, int[,] cm)
        {
            int rows = rowLabels.Length;
            int cols = colLabels.Length;
            int w = 12;

            Console.Write("True \\ Pred".PadRight(w));
            for (int c = 0; c < cols; c++)
                Console.Write(colLabels[c].PadLeft(w));
            Console.Write(" | Recall");
            Console.WriteLine();

            int total = 0, correct = 0;
            for (int r = 0; r < rows; r++)
            {
                Console.Write(rowLabels[r].PadRight(w));
                int rowSum = 0;
                for (int c = 0; c < cols; c++)
                {
                    Console.Write(cm[r, c].ToString().PadLeft(w));
                    rowSum += cm[r, c];
                    total += cm[r, c];
                    if (rows == cols && r == c) correct += cm[r, c];
                }
                double recall = rowSum > 0 && rows == cols ? 100.0 * cm[r, r] / rowSum : double.NaN;
                if (!double.IsNaN(recall))
                    Console.Write($" | {recall:F1}% ({cm[r, r]}/{rowSum})");
                else
                    Console.Write($" | n={rowSum}");
                Console.WriteLine();
            }

            if (rows == cols && total > 0)
                Console.WriteLine($"Overall Acc  : {100.0 * correct / total:F1}% ({correct}/{total})");
        }

        static void PrintBinaryTpTnFpFn(string posLabel, int[,] cm, int posIdx)
        {
            int negIdx = 1 - posIdx;
            int tp = cm[posIdx, posIdx];
            int tn = cm[negIdx, negIdx];
            int fp = cm[negIdx, posIdx];
            int fn = cm[posIdx, negIdx];
            PrintTpTnFpFnRows(new[] { posLabel }, new[] { tp }, new[] { tn }, new[] { fp }, new[] { fn });
        }

        static void PrintMultiClassTpTnFpFn(string[] labels, int[,] cm)
        {
            int n = labels.Length;
            int total = 0;
            for (int r = 0; r < n; r++)
                for (int c = 0; c < n; c++)
                    total += cm[r, c];

            var tps = new int[n];
            var tns = new int[n];
            var fps = new int[n];
            var fns = new int[n];

            for (int i = 0; i < n; i++)
            {
                int rowSum = 0, colSum = 0;
                for (int k = 0; k < n; k++)
                {
                    rowSum += cm[i, k];
                    colSum += cm[k, i];
                }
                tps[i] = cm[i, i];
                fps[i] = colSum - tps[i];
                fns[i] = rowSum - tps[i];
                tns[i] = total - tps[i] - fps[i] - fns[i];
            }

            PrintTpTnFpFnRows(labels, tps, tns, fps, fns);
        }

        static void PrintTpTnFpFnRows(string[] labels, int[] tps, int[] tns, int[] fps, int[] fns)
        {
            Console.WriteLine();
            Console.WriteLine($"{"Class",-16} {"TP",6} {"TN",6} {"FP",6} {"FN",6} {"Prec",8} {"Recall",8}");
            for (int i = 0; i < labels.Length; i++)
            {
                int tp = tps[i], tn = tns[i], fp = fps[i], fn = fns[i];
                string prec = (tp + fp) > 0 ? $"{100.0 * tp / (tp + fp):F1}%" : "n/a";
                string rec = (tp + fn) > 0 ? $"{100.0 * tp / (tp + fn):F1}%" : "n/a";
                Console.WriteLine($"{labels[i],-16} {tp,6} {tn,6} {fp,6} {fn,6} {prec,8} {rec,8}");
            }
        }
    }
}
