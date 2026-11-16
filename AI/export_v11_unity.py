#!/usr/bin/env python3
"""Export the trained TapNet v11 to the Unity `.bytes` format (+ a parity vector for the C# test).

Run after `train_tapnet_v11.py --stage final`:

    cd AI
    .venv/bin/python export_v11_unity.py

Writes `export_v11/tapnet_v11.bytes`, `export_v11/tapnet_v11_unity.json` and
`export_v11/parity_vector_v11.json`, then copies the model into `Assets/Resources/` unless
`--no-copy` is given.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tapnet_v11 import data as D            # noqa: E402
from tapnet_v11 import export as X          # noqa: E402

MODEL = ROOT / "export_v11" / "tapnet_v11"
OUT = ROOT / "export_v11"
UNITY_RES = ROOT.parent / "Assets" / "Resources"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(MODEL), help="npz/json without the extension")
    parser.add_argument("--out-dir", default=str(OUT))
    parser.add_argument("--no-copy", action="store_true", help="do not copy into Assets/Resources")
    parser.add_argument("--peak-run", type=float, default=350.0,
                        help="suggested runtime peak-detector threshold (informational)")
    parser.add_argument("--peak-floor", type=float, default=300.0)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="default modelThreshold written into the file")
    parser.add_argument("--delay-ms", type=float, default=D.POST_MS,
                        help="window end = impact + this (v11's window is symmetric, so = post_ms)")
    parser.add_argument("--cooldown-ms", type=float, default=300.0)
    args = parser.parse_args()

    arrays, meta = X.load(args.model + ".npz", args.model + ".json")
    meta["delay_ms"] = args.delay_ms
    meta["cooldown_ms"] = args.cooldown_ms
    classes = meta["classes"]
    out_dir = Path(args.out_dir)

    # real windows from the held-out split as the reference for the C# parity test
    cache = D.load_cache(str(ROOT / "cache_v11" / "v11.npz"))
    split = D.make_split(cache, seed=69)
    test_ids = split["test"][:16]
    windows = cache["arrays"]["imu"][test_ids].astype(np.float32)
    reference = np.stack([X.forward(w, arrays, meta) for w in windows])

    path = out_dir / "tapnet_v11.bytes"
    parity_path = out_dir / "parity_vector_v11.json"
    info = X.export_bytes(arrays, meta, str(path), peak_run=args.peak_run,
                          peak_floor=args.peak_floor, model_thr=args.threshold,
                          parity_windows=(windows, reference), parity_path=str(parity_path))

    unity_meta = dict(version=11, classes=classes, window=meta["window"],
                      config=meta["config"], params=meta["params"], macs=meta["macs"],
                      delay_ms=args.delay_ms, cooldown_ms=args.cooldown_ms,
                      model_threshold=args.threshold, peak_threshold=args.peak_run,
                      peak_floor=args.peak_floor,
                      preprocessing=meta["preprocessing"],
                      metrics=meta.get("metrics", {}),
                      files=dict(model=path.name, parity=parity_path.name))
    meta_path = out_dir / "tapnet_v11_unity.json"
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(unity_meta, handle, indent=1, default=str)

    print(f"wrote {path} ({info['size'] / 1024:.1f} kB, {len(info['arrays'])} arrays)")
    print(f"wrote {meta_path}")
    print(f"parity windows: {len(windows)} (torch<->numpy was {meta.get('parity_max_abs', float('nan')):.2e})")
    print(f"cfg: Fs={meta['window']['fs']} W={meta['window']['samples'] - 1} "
          f"classes={len(classes)} delay={args.delay_ms:g} ms thr={args.threshold} "
          f"peak={args.peak_run:g}/{args.peak_floor:g}")

    if not args.no_copy and UNITY_RES.is_dir():
        for source in (path, meta_path, out_dir / "parity_vector_v11.json"):
            target = UNITY_RES / source.name
            shutil.copyfile(source, target)
            print(f"copied {target}")
    print("\nUnity: TapInference.Classes must be", classes)


if __name__ == "__main__":
    main()
