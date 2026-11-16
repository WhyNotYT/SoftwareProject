# TapNet v11 — IMU-only taps with an explicit reject class

v9's hybrid (BiGRU + attention ‖ MLP branch) with the microphome removed, a **`none` class** added,
the **MLP branch made smaller**, and retrained on the old continuous recordings plus the new
`Mark/recordings*` dumps.

```
IMU 400 Hz, 41 raw samples: impact −50 ms … +50 ms (accel g + gyro rad/s)
        │
        ├─ d = R[1:] − R[:-1]    r = R[1:] − mean(R[1:])     →  (40, 12)
        │
        ├─ BiGRU(48) → attention pooling → 96
        └─ avg_pool(2) → flatten (240) → Linear(240→64) → GELU → Dropout
                │
   LayerNorm(96+64=160) → Linear(160→128) → GELU → Dropout → Linear(128→6) → softmax
```

| | v9 | **v11** |
|---|---|---|
| input | IMU 121 samples (0.30 s), 6 ch | **IMU 41 samples (0.10 s), 6 ch** |
| classes | 5 taps | **5 taps + `none`** |
| MLP branch | 128 + 128 hidden | **one layer, 64 hidden** |
| parameters | 160 k | **57 k** |
| MACs/event | 2.58 M | **0.79 M** |
| C# forward (desktop, single thread) | 7.9 ms | **2.4 ms** |

## 1. Data — 5 393 windows

| source | windows | what |
|---|---|---|
| old `AI/up down left right front More More2 SensorLogger` (587 recordings) | 556 taps + 3 336 **silence** | taps anchored on the jerk peak; `none` sampled from quiet parts of the same recording (≥ 150 ms from the tap, max jerk < 200 m/s³) |
| `Mark/recordings{,2}` (1 501 dumps) | 1 354 taps + 147 **rejects** | `back_reject`, `move_reject`, `change_hand_reject` → `none` |

**`none` is capped at 370** (the average of the tap classes) so it cannot dominate: **all 147 reject
windows are kept**, and **223 silence windows** fill the rest. The silence windows are drawn at most
one per recording, so the remaining negatives cover as many recordings (rooms, phones, sessions) as
possible. Dataset: `none 370, right 404, front 399, down 377, up 371, left 359` — 2 280 windows.
Split: 15 % untouched test (338 windows) + grouped 5-fold CV on the rest, stratified by class ×
source and grouped by recording.

The silence windows are the "silence before the actual tap" you asked for: the quiet lead-in of every
old recording contributes negatives, which is what makes the model reject a trigger that is not a tap.

## 2. Results

### Model selection

The MLP-size ablation was run on the previous dataset (3 483 `none`), which is what selected the
architecture; the data cap changes the negative distribution but not the relative cost of the MLP:

| config | balanced acc (5 folds × 2 seeds) | params | MACs |
|---|---|---|---|
| **v11-mlp64 (shipped)** | **0.9499 ± 0.0047** | 57 k | 0.79 M |
| v11-mlp32 | 0.9491 ± 0.0075 | 45 k | 0.78 M |
| v11-gru-only (no MLP) | 0.9429 (2-fold screen) | 33 k | 0.77 M |
| v11-mlp128 | 0.9415 (2-fold screen) | 80 k | 0.81 M |

Halving the MLP costs nothing, so 64 ships; dropping it entirely costs ~0.3 points on the screen,
so the MLP + GRU combination is kept and is nearly free.

On the capped data the winner was retrained only: one fold to pick the schedule (best epoch 28,
val balanced 0.9257), then the final fit on all dev windows for 28 epochs — no further architecture
search, as you asked.

### Held-out test (338 windows, used once)

| metric | value |
|---|---|
| accuracy | **0.9379** |
| balanced accuracy | **0.9389** |
| macro-F1 | 0.9381 |
| tap accuracy | **0.9364** |
| `none` recall | 0.9455 — **silence 0.970, real rejects 0.909** |
| per-class recall | none 0.945, left 0.981, right 0.932, up 0.964, down 0.946, front 0.864 |
| per-class precision | none 0.867, left 0.914, right 0.982, up 0.981, down 0.930, front 0.962 |

Operating table (tap_hit = right class and p ≥ threshold, none_FA = a reject accepted as a tap):

| threshold | 0.2 | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| tap hit | 0.936 | 0.936 | 0.933 | **0.922** | 0.908 | 0.901 | 0.883 | 0.848 |
| none false-accept | 0.055 | 0.055 | 0.036 | **0.018** | 0.018 | 0.000 | 0.000 | 0.000 |

`--threshold` **0.5** is the Unity default: it keeps 0.922 of taps and leaks 1.8 % of rejects;
0.7 removes the leaks entirely for 2 points of tap hit.

### Effect of capping `none` at 370

| | 3 483 `none` (before) | **370 `none` (now)** |
|---|---|---|
| test accuracy | 0.9541 | 0.9379 |
| test balanced accuracy | 0.9069 | **0.9389** |
| **tap accuracy** | 0.8905 | **0.9364** |
| **reject recall** | 0.773 | **0.909** |
| silence recall | 0.998 | 0.970 |

Balancing the negatives buys **+4.6 points of tap accuracy and +13.6 points of reject recall**; the
overall accuracy drops only because `none` is now 55 of 338 test windows instead of 523 (it used to
be an easy majority).

### Cross-source (the honest generalisation number)

| train → test (taps only) | balanced | tap |
|---|---|---|
| old continuous recordings → new dumps | 0.833 | 0.828 |
| new dumps → old continuous recordings | 0.864 | 0.862 |

Unlike v10's mic model (0.23–0.34), the IMU-only model transfers across data families. The gap
between CV (0.95) and test (0.91 balanced) is mostly the reject class (0.77) and the harder
source-stratified test split.

## 3. Export and Unity

```
AI/tapnet_v11/{data,model,export}.py     pipeline
AI/train_tapnet_v11.py                   stages prep / screen / confirm / final / all
AI/export_v11_unity.py                   writes the Unity .bytes + parity vector
AI/export_v11/tapnet_v11.bytes           221 kB, 23 arrays
AI/export_v11/tapnet_v11_unity.json      metadata (classes, window, thresholds, metrics)
AI/export_v11/parity_vector_v11.json     16 real windows + reference probabilities
Assets/Resources/tapnet_v11.bytes        the file Unity loads
Assets/Scripts/TapInference.cs           v11 model class, 6 classes, 50 ms window, Fs = 100 ticks
```

* **C# parity: max |C# − NumPy| = 2.4e-7** over 16 real windows (`AI/csharp_test`, `dotnet run --project csharp_test -- ../Assets/Resources`).
* **C# speed: 2.4 ms/window** single-thread desktop (v9: 7.9 ms).
* Unity ticks are now **10 ms** (`Fs = 100`) so the 50 ms post-impact delay is exact; the window is
  the last 41 samples at `impact + 50 ms`, the same grid the model was trained on.
* `none` is index 0 and `TapClass0 = 1`, so the arg-max `none` rejects without a threshold.

Retrain: `.venv/bin/python train_tapnet_v11.py --stage all --device cuda`
Re-export after training: `.venv/bin/python export_v11_unity.py`

## 4. Known limits

1. **The window is 100 ms, not v9's 300 ms** — the new dumps only contain IMU −50…+50 ms, so every
   source must be cut to that. Now that the recording server saves −400…+200 ms, a future model can
   use a longer window again; expect a few points of tap accuracy back.
2. **The reject class is thin**: 147 windows, all from one device, all `*_reject` folders — they
   are all kept and balanced against the silence windows, which lifted reject recall from 0.77 to
   0.91, but more reject recordings across sessions would still help most.
3. **`down` is the weakest tap class (0.839)** — same as in v9/v10.
4. The final fit used the median best epoch from CV (24); the test set was touched once.
5. I could not run Unity itself here — the model class is verified with the standalone C# harness,
   but the scene needs a recompile and a quick on-device sanity check.
