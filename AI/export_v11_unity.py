#!/usr/bin/env python3
"""Export the trained TapNet v11 to the Unity `.bytes` format and check it, headless.

    cd AI
    .venv/bin/python export_v11_unity.py

Writes `export_v11/tapnet_v11.bytes` (the file Unity loads), `export_v11/tapnet_v11_unity.json`
(metadata for humans) and `export_v11/parity_vector_v11.json` (16 real windows + the NumPy
probabilities the C# port has to reproduce).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tapnet_v11 import data as D            # noqa: E402
from tapnet_v11 import export as X          # noqa: E402

MODEL = ROOT / "export_v11"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(MODEL))
    parser.add_argument("--cache", default=str(ROOT / "cache_v11" / "v11.npz"))
    parser.add_argument("--delay-ms", type=float, default=50.0,
                        help="window end relative to the detector trigger (symmetric window)")
    parser.add_argument("--cooldown-ms", type=int, default=300)
    parser.add_argument("--model-threshold", type=float, default=0.30)
    parser.add_argument("--peak-run", type=float, default=250.0)
    parser.add_argument("--peak-floor", type=float, default=100.0)
    parser.add_argument("--no-cache", action="store_true",
                        help="do not regenerate the parity vectors (use the existing json)")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    arrays, meta = X.load(str(model_dir / "tapnet_v11.npz"), str(model_dir / "tapnet_v11.json"))

    bytes_path = model_dir / "tapnet_v11.bytes"
    info = X.export_bytes(arrays, meta, str(bytes_path), peak_run=args.peak_run,
                          peak_floor=args.peak_floor, model_thr=args.model_threshold,
                          delay_ms=args.delay_ms, cooldown_ms=args.cooldown_ms)
    print(f"wrote {bytes_path} ({info['size'] / 1024:.1f} kB, {len(info['arrays'])} arrays)")

    unity_meta = dict(
        version=11, classes=meta["classes"], window=meta["window"], config=meta["config"],
        params=meta["params"], macs=meta["macs"],
        delay_ms=args.delay_ms, cooldown_ms=args.cooldown_ms,
        model_threshold=args.model_threshold, peak_threshold=args.peak_run,
        peak_floor=args.peak_floor, accept_from=meta["accept_from"],
        preprocessing=meta["preprocessing"], metrics=meta.get("metrics", {}),
    )
    with open(model_dir / "tapnet_v11_unity.json", "w", encoding="utf-8") as handle:
        json.dump(unity_meta, handle, indent=1, default=str)

    if not args.no_cache and Path(args.cache).is_file():
        cache = D.load_cache(args.cache)
        split = D.make_split(cache, seed=69)
        ids = split["test"][:16]
        windows = cache["arrays"]["imu"][ids].astype(np.float32)
        reference = np.stack([X.forward(w, arrays, meta) for w in windows])
        with open(model_dir / "parity_vector_v11.json", "w", encoding="utf-8") as handle:
            json.dump(dict(input=windows[0].tolist(), logits=reference[0].tolist(),
                           inputs=windows.tolist(), logits_all=reference.tolist(),
                           classes=meta["classes"], fs=D.FS, window=D.GRID_N - 1,
                           samples_needed=D.GRID_N), handle)
        print(f"wrote {model_dir / 'parity_vector_v11.json'} "
              f"({len(windows)} windows, numpy forward)")

    print(f"cfg: Fs={D.FS} samples={D.GRID_N} classes={len(meta['classes'])} "
          f"delay={args.delay_ms:g} ms thr={args.model_threshold} "
          f"peak={args.peak_run:g}/{args.peak_floor:g}")
    print("verify with: dotnet run --project csharp_test -- " + str(model_dir))


if __name__ == "__main__":
    main()
