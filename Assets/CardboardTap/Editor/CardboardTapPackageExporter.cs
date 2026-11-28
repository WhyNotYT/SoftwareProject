// CardboardTapPackageExporter.cs - exports Assets/CardboardTap as a .unitypackage.
#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEngine;

public static class CardboardTapPackageExporter
{
    const string PackageRoot = "Assets/CardboardTap";
    const string DefaultOutput = "Build/CardboardTap.unitypackage";

    [MenuItem("Tools/CardboardTap/Export .unitypackage")]
    static void ExportInteractive()
    {
        string path = EditorUtility.SaveFilePanel(
            "Export CardboardTap", "", "CardboardTap.unitypackage", "unitypackage");

        if (!string.IsNullOrEmpty(path)) Export(path);
    }

    /// <summary>Batch-mode entry point: Unity -batchmode -quit -executeMethod CardboardTapPackageExporter.ExportToBuildFolder</summary>
    public static void ExportToBuildFolder()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(DefaultOutput) ?? "Build");
        Export(Path.GetFullPath(DefaultOutput));
    }

    public static void Export(string path)
    {
#if UNITY_6000_0_OR_NEWER
        var parameters = new UnityEditor.AssetPackage.ExportPackageParameters(
            PackageRoot, path, string.Empty, ExportPackageOptions.Recurse);
        UnityEditor.AssetPackage.Package.Export(parameters);
#else
        AssetDatabase.ExportPackage(PackageRoot, path, ExportPackageOptions.Recurse);
#endif
        AssetDatabase.Refresh();
        Debug.Log("[CardboardTap] Exported " + path);
    }
}
#endif
