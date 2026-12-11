// SlideForest.cs - Binary Random Forest inference loaded from Resources/*.bytes.
using System;
using System.IO;

internal sealed class SlideForest
{
    const int Magic = 0x534C4431; // "SLD1"

    sealed class Tree
    {
        public int[] Left;
        public int[] Right;
        public int[] Feature;
        public float[] Threshold;
        public float[] Probs;
    }

    public readonly int[] Classes;
    public readonly int NFeatures;
    public readonly int FeatureSetCode; // 1 = pcm_general_v1, 2 = v2, 3 = v3
    public readonly int NChunks;
    readonly Tree[] trees;

    public string FeatureSetName =>
        FeatureSetCode == 1 ? "pcm_general_v1" : (FeatureSetCode == 2 ? "v2" : "v3");

    public SlideForest(byte[] data)
    {
        using (var reader = new BinaryReader(new MemoryStream(data)))
        {
            int magic = reader.ReadInt32();
            if (magic != Magic)
                throw new Exception("Invalid SlideForest header");

            int nClasses = reader.ReadInt32();
            NFeatures = reader.ReadInt32();
            int nTrees = reader.ReadInt32();
            FeatureSetCode = reader.ReadInt32();
            NChunks = reader.ReadInt32();

            Classes = new int[nClasses];
            for (int i = 0; i < nClasses; i++)
                Classes[i] = reader.ReadInt32();

            trees = new Tree[nTrees];
            for (int t = 0; t < nTrees; t++)
            {
                int nNodes = reader.ReadInt32();
                var tree = new Tree
                {
                    Left = ReadIntArray(reader, nNodes),
                    Right = ReadIntArray(reader, nNodes),
                    Feature = ReadIntArray(reader, nNodes),
                    Threshold = ReadFloatArray(reader, nNodes),
                    Probs = ReadFloatArray(reader, nNodes * nClasses)
                };
                trees[t] = tree;
            }
        }
    }

    public int IndexOfClass(int cls)
    {
        for (int i = 0; i < Classes.Length; i++)
            if (Classes[i] == cls) return i;
        return -1;
    }

    public void PredictProba(double[] features, double[] outProbs)
    {
        int nClasses = Classes.Length;
        Array.Clear(outProbs, 0, nClasses);

        for (int t = 0; t < trees.Length; t++)
        {
            Tree tree = trees[t];
            int node = 0;
            while (tree.Left[node] != -1)
            {
                int f = tree.Feature[node];
                node = ((float)features[f] <= tree.Threshold[node])
                    ? tree.Left[node]
                    : tree.Right[node];
            }
            int baseIdx = node * nClasses;
            for (int c = 0; c < nClasses; c++)
                outProbs[c] += tree.Probs[baseIdx + c];
        }

        double inv = 1.0 / trees.Length;
        for (int c = 0; c < nClasses; c++)
            outProbs[c] *= inv;
    }

    static int[] ReadIntArray(BinaryReader reader, int count)
    {
        byte[] raw = reader.ReadBytes(count * 4);
        if (raw.Length != count * 4) throw new Exception("SlideForest file truncated");
        var arr = new int[count];
        Buffer.BlockCopy(raw, 0, arr, 0, raw.Length);
        return arr;
    }

    static float[] ReadFloatArray(BinaryReader reader, int count)
    {
        byte[] raw = reader.ReadBytes(count * 4);
        if (raw.Length != count * 4) throw new Exception("SlideForest file truncated");
        var arr = new float[count];
        Buffer.BlockCopy(raw, 0, arr, 0, raw.Length);
        return arr;
    }
}