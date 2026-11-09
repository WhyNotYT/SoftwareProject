# TapNet v9 — peak-gated 400 Hz hybrid MLP + BiGRU

This folder contains the redesigned tap classifier and the training pipeline that replaces
`Train_v3.ipynb` / `Train_v8.ipynb` for the current runtime:

```
accel samples ──► PeakDetector (every sample, cheap) ──► wait 60 ms ──► 400 Hz window ──► TapNet ──► class + prob
                  peakThreshold (m/s^3)                                 (once per trigger)
```

The model is **not** always-on any more, so it can be larger and bidirectional: the whole window
is available when it runs.  Target <200 ms; the exported model is **~8 ms/window** on a desktop
CPU (single thread) and 2.58 M MACs.

## What changed vs v3 / v8

| | v3 (GRU, 200 Hz) | v8 (MLP, 200 Hz) | **v9** |
|---|---|---|---|
| Trigger | always-on, every tick | peak-gated | **peak-gated** |
| Grid | 200 Hz | 200 Hz | **400 Hz (native rate of all four phones)** |
| Sequence model | uni-GRU | none | **bidirectional GRU + attention pooling** |
| Global shape | none | flatten MLP | **MLP branch on average-pooled features** |
| Slide | class | class | **removed from the outputs** |
| `none` | class | class | **removed after measurement** (see below) |
| Training floors | - | 300 m/s³ only | **100/150/200/300/500 m/s³ (timing + weak-trigger augmentation)** |
| Split | 70/15/15 by file | same | **15% untouched test + grouped 5-fold CV on the rest, stratified by class × source (phone)** |
| Speed | ~20 ms/win | ~4 ms/win | **~8 ms/win desktop CPU**, 2.58 M MACs/window |

### Should `none` stay? Measured answer: no

Two models were trained and evaluated on the **same out-of-fold files** with the same detector
operating point search:

| | 6 classes (`none` + 5 sides) | **5 classes (sides only)** |
|---|---|---|
| Window macro-F1 (val) | 0.926 | **0.965** |
| Event hit rate (OOF) | 0.823 | **0.870** |
| Accepted false/wrong per min (OOF) | 0.83 | **0.32** |
| **Test event hit / false** | 0.871 / 0.83 | **0.894 / 0.56** |

Removing `none` is better because the net is now **only ever given trigger-aligned tap windows**
during training.  On a non-tap trigger (handling, ring-down, a slide) it is out of distribution
and its maximum softmax is low, so the single `threshold` rejects it more cleanly than an explicit
`none` class — which had been stealing capacity and lowering tap recall.  `slide` recordings are
still used as hard negatives in the cache/tests, but they are not a class.

## Data

`data.py` scans every `tap_*_*.csv`, removes exact duplicates by md5, runs a line-by-line port of
`PeakDetection.cs` at nine thresholds, and caches one **context** per taken trigger.

* 699 CSV files → **587 unique recordings** (110 duplicates), **47.9 min**
* sources: `SensorLogger` 270, `More2` 179, `More` 105, `right/` 33
* classes: `front` 136, `down` 131, `up` 125, `left` 88, `right` 87, plus 20 slide recordings
* native median rate **402 Hz** accel and gyro → model grid **400 Hz** (zero-order hold, exactly
  what Unity's `Extract()` does; no interpolation)
* the cached context is anchored at `impact` and covers every delay from 20–100 ms, so a window of
  any length W and any delay is an exact slice; this keeps the cache at 45 MB and makes delay
  augmentation free.

Labels: a trigger within 80 ms of the tap's jerk peak is that tap class; every other trigger is
`none` in the cache.  The **5-class model trains only on the tap-labelled triggers**; the `none`
rows are used for the 6-class camera-obscura comparison and for hard-negative evaluation.
Splits are **by recording** and stratified by `(class, source)`, so no near-duplicate window leaks
and every fold/test sees every phone.

## Model (`model.py`) — final config

```
R: (W+1, 6) raw ZOH window (accel g, gyro rad/s)
d = R[1:] - R[:-1]                     r = R[1:] - mean(R[1:])
x = concat(d/scale_d, r/scale_r)       # 12 channels
├─ BiGRU(H=48) → attention pooling → g (2H)
└─ avg_pool(x, 2) → flatten (channel-major) → MLP(128, 128, GELU, dropout)
concat(g, mlp) → LayerNorm → Linear(128) → GELU → dropout → Linear(5) → softmax
```

Final config: `no-none-hybrid-h48-m128-w30` — W=120 (0.30 s), **160k parameters**,
2.58 M MACs.  Training: class-balanced over the 5 sides, gain 0.5–1.6×, ±5° tilt, noise at the
measured sensor sigma, label smoothing 0.05, AdamW + Muon on the recurrent/first-MLP matrices,
EMA 0.995, cosine LR, early stopping on val balanced accuracy.  The final fit uses the median best
epoch of the CV runs.  Everything is selected on the dev set; the 88-recording test set is used
once.

A targeted second sweep (smaller MLP + source-balanced sampling, 5 configs × 2 folds) did **not**
beat the chosen model (best 0.9236 vs 0.9259 val macro-F1), so it was not promoted.

## Final held-out test results

88 recordings from all four sources, 85 tap files, 7.3 min:

* **event hit 0.894**, accepted false/wrong **0.56/min** at `peakThreshold = 250`,
  calibrated `modelThreshold = 0.20`, delay 60 ms.  The **shipped Unity defaults are stricter**
  (`peakThreshold = 350`, `threshold = 0.80`); at that pair the test table is roughly
  0.81-0.82 hit / ~0.1 false per min.  See the Unity integration note below.
* window accuracy **0.94**, macro-F1 **0.94** (left 0.96, right 0.89, up 0.92, down 1.00, front 0.94)
* light / medium / hard taps: **0.783 / 0.919 / 0.960**
* per source: More 0.933, More2 0.893, SensorLogger 0.865, right 1.000
* delay 20/40/60/80/100 ms: hit 0.894 / 0.906 / 0.894 / 0.894 / 0.882
* detector ceiling on the same test files: 0.953 at floor 200/300, 0.941 at floor 250
* C# ↔ PyTorch parity **5.3e-6**; C# forward **7.9 ms/window** single-thread desktop

## Detector ceiling (important)

At 300 m/s³ the detector catches **89.8%** of taps over the whole dataset (`up` 83%, `front` 88%,
`down` 92%, `left` 95%, `right` 93%).  No classifier can recover a tap the detector never reports.
The model is trained down to 100 m/s³ so you can lower `peakThreshold` if you prefer more
sensitivity; the extra triggers that appear there are rejected by the model threshold.  On the
final test the detector ceiling is 95.3% at 200–300 m/s³.

## Run

```bash
cd AI
.venv/bin/python train_tapnet_v9.py --stage all --device cuda --unity
```

Everything is logged to `AI/logs/tapnet_v9_all_<timestamp>.log` (stdout is tee'd).  Add `--resume`
to reuse finished fold checkpoints after an interruption.

Quick smoke test on CPU (~2 min, 8 epochs, one config):

```bash
.venv/bin/python train_tapnet_v9.py --stage all --quick --configs hybrid-h48-m128-p2-w30 --device cpu
```

Useful flags: `--screen-folds 0,1`, `--screen-seeds 0`, `--confirm-seeds 0,1`, `--top 2`,
`--max-fa 3.0`, `--epochs 60`, `--steps 100`, `--force-prep`, `--unity`.

## Unity integration

* `Assets/Scripts/TapInference.cs` parses the v9 header and runs the hybrid forward; classes are
  `left, right, up, down, front`, `TapClass0 = 0`.  There is no `none`; a low maximum softmax is
  rejected by `threshold`.
* `Assets/Resources/tapnet.bytes` is the exported 5-class model (624 KB);
  `tapnet_meta.json` documents the arrays, thresholds and test metrics.
* `AI/csharp_test/` is a standalone .NET parity harness for the same `TapNet` class
  (`dotnet run --project csharp_test -- ../Assets/Resources`).
* Runtime: 400 Hz sensor period (`sensorPeriodUs = 2500`), 60 ms window end, 260 ms cooldown,
  `W+1` raw samples on the model grid, accept the arg-max when its probability ≥ `threshold`.
* **Unity now starts at `peakThreshold = 350` and `threshold = 0.80`**, not the model file's
  calibrated 250 / 0.20.  At that pair the delivered test table gives roughly
  **0.81-0.82 hit / ~0.1 false per min**.  Set `useModelPeakThreshold = true` and/or
  `useModelThreshold = true` on `TapInference` to load the calibrated 250 / 0.20 values instead.
  The stricter defaults are what the app ships with; the debug slider goes down to 0.05 and the
  detector slider down to 100 m/s³.

The 6-class reference export is kept in `AI/export_main/` for comparison; it is **not** the model
in `Assets/Resources/`.
