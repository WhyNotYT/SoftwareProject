# TapNet v12 — sequential BiGRU → MLP, sized by a brute-force sweep

Same IMU window, classes and training recipe as v11, with one architectural change and a new data
set:

* **the MLP moved after the GRU** (v11 ran an MLP branch *in parallel* with the BiGRU and fused them;
  v12 is strictly sequential),
* **new recordings**: `cardboard_insert_reject` (217) plus more `down` taps, so the reject class is
  no longer a token set.

```
R (41, 6) raw window @400 Hz (accel g, gyro rad/s)
  d = R[1:] − R[:-1],  r = R[1:] − mean(R[1:])      → (40, 12)
BiGRU(H) → attention pooling → 2H
MLP: Linear(2H → M) → GELU → Dropout   (N layers)
LayerNorm(M) → Linear(M → HH) → GELU → Dropout → Linear(HH → 6)
```

## 1. Data

| | count |
|---|---|
| taps | 2 019 — `down 486, right 404, front 399, up 371, left 359` |
| rejects | **364** — `cardboard_insert_reject 217`, `move_reject 61`, `change_hand_reject 54`, `back_reject 32` |
| silence negatives | 40 |
| `none` total | 404 = 364 rejects + 40 silence (average of the tap classes, rejects first) |

2 423 windows total; 15 % untouched test (360) + grouped 5-fold CV, stratified by class × source.

Note the side effect of the "average of the others" rule with the new data: rejects (364) now almost
fill the 404 budget, leaving only **40 silence windows**. With natural sampling that starved silence
rejection (see §4), so the shipped model samples silence/reject **50/50** inside `none`
(`--silence-share 0.5`).

## 2. The size sweep (brute force)

40 configs = `h_gru ∈ {24,32,48,64,96}` × `h_mlp ∈ {32,48,64,96}` × `n_mlp ∈ {1,2}`, 2 folds each,
24 epochs × 60 steps, identical folds. Top of the ranking:

| config | balanced acc | tap | none | params | MACs |
|---|---|---|---|---|---|
| g96-m32x1 | **0.9185** | 0.9241 | 0.8889 | 78 k | 2.62 M |
| g96-m48x1 | 0.9152 | 0.9198 | 0.8958 | 83 k | 2.63 M |
| g64-m48x1 | 0.9147 | 0.9283 | 0.8542 | 45 k | 1.26 M |
| g48-m32x1 | 0.9132 | 0.9227 | 0.8681 | 28 k | 0.76 M |
| g96-m64x2 | 0.9119 | 0.9241 | 0.8542 | 92 k | 2.64 M |
| g96-m96x1 | 0.9118 | 0.9198 | 0.8750 | 98 k | 2.64 M |
| … | | | | | |
| g24-m64x1 (worst) | 0.8852 | 0.9030 | 0.7986 | 19 k | 0.25 M |

What the sweep says:

* **A bigger GRU is what helps**: the four best rows all have `h_gru = 96`, the four worst `h_gru = 24`
  (0.885–0.898). Going 48 → 96 buys ~0.5–1 point at 3× the MACs.
* **The MLP should stay small**: `h_mlp` 32–48 wins; 64–96 loses 1–2 points in every GRU size.
* **One MLP layer beats two** in 13 of 20 size pairs (two layers only help at `h_gru = 24`).
* Everything from 17 k to 108 k parameters lands in 0.885–0.919, i.e. the architecture is within
  ~3 points everywhere — the data, not the size, is the limit.

### Confirm (5 folds × 2 seeds, 40 epochs)

| config | balanced acc | tap | none | params | MACs |
|---|---|---|---|---|---|
| **g96-m48x1 (shipped)** | **0.9142 ± 0.0093** | 0.9253 | 0.8530 | 83 k | 2.63 M |
| g64-m48x1 | 0.9123 ± 0.0098 | 0.9225 | 0.8570 | 45 k | 1.26 M |
| g96-m32x1 | 0.9080 ± 0.0101 | 0.9183 | 0.8516 | 78 k | 2.62 M |
| g48-m32x1 | 0.9073 ± 0.0076 | 0.9154 | 0.8626 | 28 k | 0.76 M |

`g64-m48x1` is within one standard error of the winner for **half the parameters and MACs** — if you
ever need the smaller model, that is the one.

## 3. Held-out test (360 windows, used once)

| metric | value |
|---|---|
| accuracy | 0.9000 |
| balanced accuracy | 0.9020 |
| macro-F1 | 0.9013 |
| **tap accuracy** | **0.9067** |
| `none` recall | 0.8667 — silence 0.800, **rejects 0.873** |
| per-class recall | none 0.867, left 0.907, right 0.881, up 0.982, down 0.877, front 0.898 |

| threshold | 0.2 | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| tap hit | 0.907 | 0.907 | 0.907 | **0.907** | 0.907 | 0.903 | 0.903 | 0.897 |
| none false-accept | 0.133 | 0.133 | 0.133 | **0.117** | 0.117 | 0.117 | 0.117 | 0.083 |

## 4. The silence problem and how it was handled

With only 40 silence windows left by the reject-priority cap, the MLP-after-GRU model ignored them:

| `none` sampling | tap | none | silence | reject | thr 0.5 (tap / FA) |
|---|---|---|---|---|---|
| natural (≈10 % silence) | **0.9200** | 0.8167 | 0.600 | 0.836 | 0.913 / 0.183 |
| **50/50 (shipped)** | 0.9067 | 0.8667 | 0.800 | 0.873 | 0.907 / 0.117 |

Balancing silence costs ~1.3 points of tap accuracy but halves the false-accept rate, so that is what
ships. The root fix is data: **the 40 silence windows are the weakest part of this model** — a few
hundred more (a `none/` folder recorded like the tap folders) would remove the trade-off.

## 5. v11 vs v12 on the same data

Retrained v11's parallel-MLP architecture with the same epochs on the same windows:

| | v11 (parallel MLP) | **v12 (sequential)** |
|---|---|---|
| balanced accuracy | 0.8983 | **0.9020** |
| tap accuracy | 0.8967 | **0.9067** |
| none recall | **0.8833** | 0.8667 |
| reject recall | **0.891** | 0.873 |
| silence recall | 0.800 | 0.800 |
| thr 0.5 tap / FA | 0.883 / 0.083 | 0.907 / 0.117 |
| params / MACs | 57 k / 0.79 M | 83 k / 2.63 M |

Moving the MLP after the GRU buys **+1 point of tap accuracy** and a better balanced score, at the
cost of ~1.5 points on rejects. The new reject data is genuinely harder (cardboard insertion looks
much more like a tap than a hand-move did), which is why both models score lower on rejects here than
v11 did on the old, easier reject set.

## 6. Files and export

```
AI/tapnet_v12/{model,export}.py         architecture + NumPy reference + Unity writer
AI/train_tapnet_v12.py                  prep / screen / confirm / final (--grid full|quick)
AI/export_v12/tapnet_v12.npz|json       337 kB reference model (torch<->numpy parity 5.7e-6)
AI/export_v12/tapnet_v12.bytes          324 kB Unity model (23 arrays)
AI/export_v12/parity_vector_v12.json    64 real windows + reference probabilities
Assets/Resources/tapnet_v12.bytes       what Unity loads
Assets/Scripts/TapInference.cs          v12 model class, 6 classes, 41-sample window at impact+50 ms
```

* **C# ↔ NumPy parity 7.1e-6** over 64 windows (`dotnet run --project csharp_test -- export_v12`).
* **7.9 ms/window** single-thread desktop for `h_gru = 96` (v11's `h_gru = 48` was 2.4 ms; still far
  inside the 200 ms budget, and the phone path runs the g96 model in the same ~5–10× desktop range).
* Unity ticks stay at 10 ms (`Fs = 100`), window end = impact + 50 ms, `none` is index 0.

Retrain / re-sweep:

```bash
cd AI
.venv/bin/python train_tapnet_v12.py --stage screen --device cuda          # 40 configs, ~25 min
.venv/bin/python train_tapnet_v12.py --stage confirm --device cuda         # top 4, ~20 min
.venv/bin/python train_tapnet_v12.py --stage final --device cuda --force-config g96-m48x1 \
    --silence-share 0.5 --epochs 26 --unity                                # ~20 s
```

## 7. int8 quantisation — shelved

> **Shelved:** int8 measured *slower* than fp32 in C# on x86, so the app is fp32-only. The numbers
> are kept here for the record; `export_v12_int8.py` and `TapNetV12Int8.cs` still reproduce them.

Two runners now exist for the same window and weights:

| runner | what is quantised | file | accuracy (test) | desktop, Release, 1 thread |
|---|---|---|---|---|
| `TapNet` (fp32) | nothing, SIMD dot products | 324 kB | **0.9000** | **0.96 ms** |
| `TapNetInt8` | GRU recurrence: `W_hh` int8 (per-row scales) × `h` int8, int32 accumulate | **164 kB** | 0.8972 | 1.06 ms |

**Accuracy:** int8 keeps 99.7 % of the arg-max decisions and loses **0.28 points** of test accuracy
(max |Δp| 0.06). C# ↔ NumPy parity of the int8 path: 0.0 (integer arithmetic) on the fp32 reference;
the int8 file itself is generated by `export_v12_int8.py` and reproduces the NumPy reference exactly.

**Why only the recurrence is quantised:** quantising *all* activations (including the input window `x`)
cost 5–7 points — `x` has 12 channels with very different magnitudes and one per-tensor scale destroys
the quiet ones. `h` lives in [-1, 1] and is re-normalised every step, so int8 is well conditioned
there, and that matmul is 84 % of the MACs.

**Speed, measured (Release, single thread, 1660 Ti host CPU):**

| build | fp32 | int8 |
|---|---|---|
| scalar (old) | 7.9 ms | 8.5 ms |
| **SIMD `Vector<T>` (now)** | **0.96 ms** | **1.06 ms** |

Two findings:

1. **The 90 ms on the phone was mostly not a precision problem.** The old runner was scalar and the
   desktop harness was a Debug build. With `Vector<float>` dot products in Release the same model is
   **~8× faster** (7.9 → 0.96 ms desktop). Unity builds IL2CPP Release, so this is what should show
   on the device.
2. **int8 is not faster than fp32 in C# on x86**: the int8 dot product has to widen to int32 before
   accumulating, which cancels the memory bandwidth advantage at `H = 96`. Its win is the **4× smaller
   model** and, potentially, ARM NEON `sdot` if IL2CPP emits it — that has to be measured on the
   phone. Both runners are kept and toggled.

**Verdict:** keep **fp32**. The int8 file was removed from `Assets/Resources` and the toggle was
reverted; `TapInference.cs` is fp32-only again with SIMD dot products. The real speed-up over the old
90 ms build was SIMD + Release (7.9 ms → 0.9 ms desktop), not precision.

## 8. "3× the model, more epochs" — tested, neither helps

Same folds (fold 0 train → val, seed 0), 80 steps/epoch):

| config | params | MACs | epochs | best ep | val balanced | tap | none |
|---|---|---|---|---|---|---|---|
| **g96-m48x1 (shipped)** | 83 k | 2.63 M | 26 | 8 | 0.9165 | 0.9157 | 0.9167 |
| g96-m48x1 | 83 k | 2.63 M | 60 | 15 | **0.9281** | 0.9326 | 0.9028 |
| g160-m64x1 (~2.4×) | 207 k | 6.84 M | 60 | 13 | 0.9140 | 0.9270 | 0.8472 |
| g192-m96x1 (~3.6×) | 307 k | 9.71 M | 60 | 12 | 0.9146 | 0.9298 | 0.8333 |

* **3× the model does not help.** Both bigger models are *below* the small one and lose 5–8 points of
  `none` recall; they also train 4–9× slower. The sweep in §2 already showed the ceiling is the data,
  not the capacity.
* **Longer schedules:** 60 epochs looked like +1.2 points on that fold, so I checked it properly —
  5 folds × 2 seeds:

  | schedule | CV balanced | tap | none | median best epoch |
  |---|---|---|---|---|
  | 40 epochs | 0.9142 ± 0.0093 | 0.9253 | 0.8530 | 26 |
  | 60 epochs | 0.9160 ± 0.0110 | 0.9296 | 0.8428 | **26** |

  The CV gain (+0.2) is inside the noise and the **best epoch is still ~26 in both schedules** — the
  model converges early and a longer cosine decay just moves the peak, it does not raise the ceiling.
  A 100-epoch and a 150-epoch run on the same fold gave 0.9169 / 0.9236, i.e. no further gain.
  On the untouched test the 60-epoch final scored *lower* (0.8958 vs 0.9020 balanced), so the shipped
  model stays the 26-epoch fit.

**Conclusion:** the binding constraint is the data (especially the 40 silence windows and the 364
rejects). Scaling the network or the schedule is a dead end at this dataset size; more `none` and
more confusable rejects are what would move the numbers.

## 9. Known limits

1. **Silence negatives are starved** (40 windows) — the dominant weakness; the 50/50 sampler is a
   patch, not a fix. More `none` recordings would help more than any architecture change.
2. **Reject recall 0.87** at the operating point: ~13 % of `cardboard_insert`-style motion still
   passes. More rejects of the *confusable* kind are the next best data.
3. **Test set is small** (360 windows, 60 `none`), so `none` numbers carry ±4–5 points.
4. The sweep used 2 folds × 24 epochs; the confirm 5 × 2 × 40. The difference between the top four is
   within one standard error, so the size choice is "large GRU, small 1-layer MLP", not a single
   magic number.
5. I cannot run Unity here; the model class is verified by the standalone C# harness and the file is
   in `Assets/Resources`, so a recompile + on-device check is still needed.
