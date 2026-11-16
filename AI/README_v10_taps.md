# TapNet v10 — taps + rejects, IMU + microphone (no slide class)

Trained and evaluated implementation of the tap half of [`Plan_tapnet_v10_2.md`](Plan_tapnet_v10_2.md):
the same GRU-only design and feature front-end, **without the slide class**, plus a `none` class
built from the `*_reject` recordings, and a live CPU inference server that speaks the Android app's
protocol.

```
Mark/recordings{,2}/fft/{motion_sensors,mic}/<mode>/NNNN.{csv,wav}
        │
        ├─ anchor: strongest |d accel/dt| in the dump  (= the impact)
        │
        ├─ IMU  t_imp −50 … +50 ms on a 400 Hz grid (41 samples)
        └─ mic  t_imp +0 … +330 ms at 16 kHz (5280 samples)
                │
   features ────┴── IMU 10 frames × 168  +  mic 32 frames × 64
                │
            BiGRU(32) → attn ‖ BiGRU(32) → attn → LayerNorm → 128 → GELU → 6 classes
```

## 1. Data

`tapnet_v10/data.py` scans both roots, dedupes, and caches the raw windows.

* **1501 pairs** from `Mark/recordings` (719) and `Mark/recordings2` (782)
* classes: `right` 325, `down` 263, `up` 258, `left` 254, `front` 254, **`none` 147**
  (`back_reject` 32, `move_reject` 61, `change_hand_reject` 54)
* `top→up`, `bottom→down`; every `*_reject` folder → `none`
* two dump layouts are handled: old (IMU −50…+50 ms, mic 0…+400 ms, no sidecar) and new
  (IMU −400…+200 ms, mic −400…+400 ms, sidecar) — 56 of the files are the new one
* split: 15 % untouched test (223 files) + grouped 5-fold CV on the rest, stratified by
  class × recording root

**Windowing is the same in training and at runtime** (`data.build_windows`, shared by
`train_tapnet_v10.py` and the live server): zero-order hold per sensor, edge-held where a stream
does not reach.

## 2. Features (NumPy, one code path for training and inference)

| branch | frames | dims | content |
|---|---|---|---|
| IMU | 10 × 10 ms | 168 | signed jerk stack (4 samples × 6 ch), complex STFT of the 16-sample frame end: `log1p(|X|)`, `g·cos φ`, `g·sin φ` for bins 1–8 (25–200 Hz) |
| mic | 32 × 10 ms | 64 | **each channel is divided by its own RMS over the 330 ms window** ("normalised within the window"), pre-emphasised, 16 log-spaced bands 200–7800 Hz (`log P` for L and R), plus inter-channel coherence `Re C_b, Im C_b` |

0.7 ms per file; the 100 ms IMU window is the limit of this dataset (the new server's wider dumps
would allow 300 ms, but only 56 files have them).

**Audio normalisation.** Both channels are normalised *within the window* by their own RMS
(`features.MIC_NORM = "window_rms"`, with a 1-count floor so a digitally silent channel is not
amplified). Multiplying a channel by any factor therefore leaves its features unchanged — verified
numerically (feature difference 7e-26 for a ±8 dB per-channel change on normal windows; the only
exceptions are the 3 % of windows that carry a near-dead channel, where the 1-count floor
deliberately binds, and the 80-window end-to-end check keeps the same accuracy: 0.912 → 0.912).

The normalisation mode is written into the exported model and the server refuses to run a model whose
normalisation differs from the code. The previous 20th-percentile noise-floor normalisation is still
available (`MIC_NORM="floor"`) and its model is kept as `export_v10/tapnet_v10_taps_floor.*` for
comparison.

## 3. Model

```
IMU (10,168) → BiGRU(32) → attention pool → 64 ┐
mic (32,64)  → BiGRU(32) → attention pool → 64 ┴→ LayerNorm(128) → Linear(128) → GELU → Dropout → Linear(6)
```

**77 k parameters, 1.03 M MACs/event** (v9: 160 k / 2.58 M) — inside the plan's budget. Two GRUs
because the two streams have different lengths; everything else follows the plan (GRU only, no MLP,
attention pooling, per-group scaling).

Training: class-balanced sampling, AdamW + Muon on the recurrent matrices, EMA 0.995, cosine LR,
label smoothing 0.05, grad-clip, early stop on val balanced accuracy, 40 epochs × 60 steps.
Augmentation is applied in **feature space** (the features are cached): IMU gain 0.5–1.6× plus noise,
per-channel mic gain ±1.5 dB, simulated room noise, ±1 frame mic shift.

## 4. Results

### Ablation (2 folds, 1 seed, identical folds)

| config | balanced acc | macro-F1 | tap | none | params | MACs |
|---|---|---|---|---|---|---|
| **fused (IMU+mic, phase)** | **0.9373** | 0.9354 | 0.9381 | 0.940 | 77 k | 1.03 M |
| fused without IMU phase | 0.9225 | 0.9237 | 0.9402 | 0.840 | 77 k | 1.03 M |
| IMU only, no phase | 0.9076 | 0.9038 | 0.9103 | 0.900 | 49 k | 0.40 M |
| IMU only | 0.8654 | 0.8636 | 0.8804 | 0.800 | 49 k | 0.40 M |
| mic only | 0.6408 | 0.6481 | 0.6367 | 0.680 | 41 k | 1.01 M |

The microphone adds **~2–6 points** over IMU only; on its own it is weak (42 % of the dumps have a
mic SNR below 5). IMU *phase* helps the fused model slightly and hurts IMU-only, so the fused model
keeps it.

### Full CV and held-out test

| | value |
|---|---|
| 5-fold × 2-seed CV (fused) | balanced accuracy **0.9369 ± 0.0088**, F1 0.9348, tap 0.9401, none 0.9240 |
| **test (223 files, used once)** | accuracy **0.9596**, balanced **0.9587**, macro-F1 **0.9597**, tap 0.9602, **none 0.9545** |
| per class recall | none 0.955, left 0.974, right 0.979, up 0.974, down 0.897, front 0.974 |
| per root | recordings 0.916, recordings2 1.000 |
| compute | **2.8 ms median, 3.1 ms p95** (features + forward, NumPy, server CPU) |
| data latency | 333 ms from the trigger (dominated by the 330 ms audio window) |
| torch ↔ NumPy parity | 5.2e-5 |

Operating table on the test set (tap hit = correct class and p ≥ threshold, none_FA = a `none`
dump being accepted as a tap):

| threshold | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| tap hit | 0.960 | 0.960 | 0.950 | 0.915 | 0.876 | 0.836 | 0.736 | 0.532 |
| none false-accept | 0.045 | 0.045 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

`--threshold 0.3` (the server default) keeps 0.960 of taps and accepts 4.5 % of the rejects;
`0.4` removes the false accepts and still keeps 0.950.

### Effect of the audio normalisation

Same data, same split, same recipe — only `features.MIC_NORM` differs:

| | noise-floor (previous) | **window RMS (current)** |
|---|---|---|
| 5-fold × 2-seed CV balanced acc | 0.9308 ± 0.0075 | **0.9369 ± 0.0088** |
| test accuracy | 0.9283 | **0.9596** |
| test balanced accuracy | 0.9267 | **0.9587** |
| test tap / none | 0.9303 / 0.9091 | **0.9602 / 0.9545** |
| mic-only CV | 0.6312 | 0.6408 |
| temporal split | 0.8165 | 0.8011 |
| cross-device `recordings→recordings2` | 0.3225 | 0.2276 |
| cross-device `recordings2→recordings` | 0.2979 | 0.3350 |
| invariance to a per-channel gain | none | **exact** |

Normalising within the window is worth **+3.1 points of accuracy and +4.5 points on the reject class**,
and makes the microphone input independent of gain/AGC. It does **not** fix cross-device transfer
(see below), so that gap is not a gain problem.

### ⚠ Generalisation is the real limitation

| evaluation | fused | IMU only | mic only |
|---|---|---|---|
| random split (test above) | 0.960 | 0.910 | 0.64 |
| **temporal** (train on the first 70 % of each folder, test on the rest) | **0.801** | 0.787 | 0.50 |
| **cross-device** (train on `recordings`, test on `recordings2`) | **0.23** | **0.55** | 0.19 |

* The honest expectation for tomorrow, same phone and room, is the **temporal number (~0.80)**, not
  0.96: files from one session appear in both sides of a random split. In that temporal split the
  reject class drops to **0.70** recall (it was recorded in one session only), i.e. the false-accept
  rate on `*_reject` motion will be higher in a new session than the test table suggests.
* Both numbers are reproducible from the pipeline: `--stage confirm` prints the device-held-out and
  the temporal diagnostic.
* Training on one recording root and testing on the other collapses. The failure is **not** a
  rotated phone or a label permutation (the best label permutation is the identity); the IMU carries
  transferable information (0.55), while the **microphone branch learns room/device-specific
  patterns and drags the fused model down to 0.22**.
* Consequences: use the fused model on a phone that contributed training data; for a new phone
  (or a re-mounted phone) retrain with some of its data, or use the IMU-only export
  (`export_v10/tapnet_v10_taps_imu.npz`, 0.91 in-distribution / 0.55 cross-device).

## 5. Files

```
tapnet_v10/{data,features,model,export}.py      pipeline (NumPy features, torch model)
train_tapnet_v10.py                             stages: prep / screen / confirm / final / all
Mark/tools/server_tapnet_v10_cpu.py             live inference over the app's TCP protocol + replay
Mark/tools/simulate_phone_dump.py               stream a recorded dump into a server (no phone needed)
export_v10/tapnet_v10_taps.{npz,json}           fused model (default)
export_v10/tapnet_v10_taps_imu.{npz,json}       IMU-only variant
checkpoints_v10/final_taps.pt                   torch checkpoint of the exported fused model
logs/tapnet_v10_<stage>_<timestamp>.log         training logs
```

## 6. Running it

### Train (GPU)

```bash
cd AI
.venv/bin/python train_tapnet_v10.py --stage all --device cuda
```

Stages: `prep` (cache + split), `screen` (the ablation above), `confirm` (5 folds × 2 seeds +
device-held-out diagnostic), `final` (fit on dev, evaluate the test set once, export). `--quick`
runs a 10-epoch smoke test. Everything is logged to `logs/`.

### Live inference with the phone

```bash
cd AI
.venv/bin/python Mark/tools/server_tapnet_v10_cpu.py --port 5000 --threshold 0.3
```

Then point the app at the PC's IP on port 5000 (it is the same protocol as the recording server, so
no app change is needed). Each decision prints one line:

```
18:55:30  RIGHT              p=0.941  compute 3.3 ms  data-latency 333 ms  | none:0.01 left:0.01 right:0.94 …
```

Options: `--model export_v10/tapnet_v10_taps_imu` (IMU-only), `--threshold`, `--log-csv`, `--debug`
(prints the window the model received), `--fft-area/--fft-ratio` (trigger sensitivity),
`--replay [dirs]` + `--replay-split test` (offline evaluation).

### Test without the phone

```bash
# replay the held-out dumps (the honest number, same as the training log)
.venv/bin/python Mark/tools/server_tapnet_v10_cpu.py --replay --replay-split test

# push a recording through the live server at real-time speed and check the decision
.venv/bin/python Mark/tools/server_tapnet_v10_cpu.py --port 5099 --debug      # terminal 1
.venv/bin/python Mark/tools/simulate_phone_dump.py \
    --csv Mark/recordings2/fft/motion_sensors/right/0005.csv \
    --wav Mark/recordings2/fft/mic/right/0005.wav --port 5099 --speed 1       # terminal 2
```

`--replay` without `--replay-split test` replays everything, **including the training files**, so its
accuracy is optimistically biased; use it only as a plumbing check.

## 7. Troubleshooting the live server

**"Every tap is RIGHT."** That is what the model does when the **microphone window is silent**: with
the mic zeroed or constant, all 223 test dumps are classified `right` at 0.86–0.95 confidence
(reproduced offline). It means the audio timeline and the sensor timeline disagree, so the requested
330 ms audio window fell outside the buffered audio and was filled with a constant.

The server now:

* prints `audio/sensor start offset: ±X ms` once, when the first audio chunk and the first accel
  sample are both seen;
* never feeds a constant window — if the window would overlap the audio buffer by less than 50 % it
  moves the window inside the audio and prints
  `WARNING: the audio timeline does not match the sensors … Suggested: --audio-offset-ms ±X`;
* prints `WARNING: the microphone window is silent (rms …)` if the audio is quiet;
* with `--debug`, prints `mic_rms`, the window shift and the first samples of both streams;
* with `--dump-window DIR`, saves every classified window (`imu`, `mic`, `probs`, times) so it can be
  inspected offline.

So, if taps come out as one class:

1. run with `--debug --dump-window .live_dump` and tap 3–4 times on different sides;
2. look at `mic_rms` in each `[debug]` line — a value around 0 means the audio is not arriving at
   the tap time; a normal tap is 50–250;
3. if the timeline warning appears, re-run with the suggested `--audio-offset-ms X` (X in ms, added
   to the audio timestamps) and the warning should disappear and `shift` become `+0 ms`;
4. send me one `.live_dump/NNNN.npz` — it contains both raw windows, so the exact cause (silence,
   wrong time, clipping, wrong channel) is visible immediately.

Normal values for reference: `shift +0 ms`, `mic_rms 50–250`, `data-latency 330–345 ms`,
`compute 3–4 ms`, and `audio/sensor start offset` within a few tens of ms.

## 8. What is not done / known limits

1. **No slide class** (as requested). `Mark/slide_detector.py` and the slide server from Phase 1 are
   untouched and ready for the slide half later.
2. **100 ms of IMU only** — every old dump provides exactly ±50 ms. Recording with
   `server_fft_microphone_stereo_slide.py` (IMU −400…+200 ms) would let the IMU window grow to
   0.3 s, which v9 showed is worth several points.
3. **Rig/session overfitting** (§4): the biggest gap. More sessions with the phone re-seated, and the
   mic branch either regularised further or dropped, are the fixes.
4. **`none` is only from one phone** — all three reject folders were recorded on the
   `recordings` root, so the reject class is single-device.
5. Not measured: phone CPU time, Android audio-buffer latency, other phones. The 3.2 ms is
   desktop/server NumPy; a phone will be 2–3× slower, still far inside 200 ms.
