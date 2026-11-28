#!/usr/bin/env python3
"""Quantise the exported TapNet v12 to int8 (GRU recurrence) and report the accuracy drift.

    cd AI
    .venv/bin/python export_v12_int8.py            # writes export_v12/tapnet_v12_int8.bytes

The int8 file is self-contained (fp32 tails included) so Unity can load it without the fp32 file.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tapnet_v11 import data as D            # noqa: E402
from tapnet_v12 import export as X          # noqa: E402
from tapnet_v12 import quantize as Q        # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(ROOT / "export_v12"))
    parser.add_argument("--cache", default=str(ROOT / "cache_v12" / "windows.npz"))
    parser.add_argument("--s-h", type=float, default=Q.DEFAULT_S_H)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    out = model_dir / "tapnet_v12_int8.bytes"
    info = Q.build(str(model_dir), str(out), s_h=args.s_h)
    arrays, meta = X.load(str(model_dir / "tapnet_v12.npz"), str(model_dir / "tapnet_v12.json"))
    print(f"wrote {out} ({info['size'] / 1024:.0f} kB)")

    cache = D.load_cache(args.cache)
    split = D.make_split(cache, seed=69)
    windows = cache["arrays"]["imu"][split["test"]].astype(np.float32)
    labels = cache["arrays"]["y"][split["test"]]
    fp = np.stack([X.forward(w, arrays, meta) for w in windows])
    q8 = np.stack([Q.forward_int8(w, info["quant"], meta) for w in windows])
    print(f"test ({len(windows)} windows): fp32 acc {float((fp.argmax(1)==labels).mean()):.4f} | "
          f"int8 acc {float((q8.argmax(1)==labels).mean()):.4f} | "
          f"arg-max agreement {float((fp.argmax(1)==q8.argmax(1)).mean()):.4f} | "
          f"max |dp| {float(np.abs(fp-q8).max()):.4f}")


if __name__ == "__main__":
    main()
