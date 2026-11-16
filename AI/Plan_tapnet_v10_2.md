# Phase 2 — design, implement and train `tapnet_v10`; run it on the server CPU

Part of [`Plan.md`](Plan.md). Requires the data from [`Plan_tapnet_v10_1.md`](Plan_tapnet_v10_1.md) §6.

**Objective.** A GRU-only, mic + IMU, derivative + complex-FFT classifier for
`left, right, up, down, front, slide` (+ optional `none`), trained and selected with the v9 methodology,
exported to a documented format, and demonstrated live in `Mark/server_tapnet_v10_cpu.py`
(inference on the server CPU instead of Unity).

**Precondition check (first thing done):** `check_dataset.py` green, sidecars present, ≥ 3 sessions per class,
slide count ≥ 100, `stream_*` ≥ 8 min. If counts are lower, the plan still runs but the CV/test numbers get wide
intervals (≈ ±12 points at n = 25 events); I will say so in every table instead of hiding it.

---

## 1. Deliverables

```
tapnet_v10/
  data.py       scan the new layout, sidecars, cache, splits, trigger-aligned window sampler
  features.py   the feature front-end: torch version (training) + NumPy twin (server, export, C# reference)
  model.py      TapGRU, augmentation, training loop (Muon/AdamW/EMA as v9), event-level evaluation
  export.py     v10 .bytes writer + NumPy reference forward + parity test
  infer.py      streaming helpers shared by the server: ring buffers, trigger engine, windowing
train_tapnet_v10.py          --stage prep|screen|confirm|final|all  (same CLI as v9)
Mark/server_tapnet_v10_cpu.py
README_v10.md
logs/tapnet_v10_<stage>_<timestamp>.log
```

## 2. Step plan

| Step | Work | Output / check |
|---|---|---|
| **P2.0 Data audit & loader** | Scan `Mark/recordings/**/motion_sensors/<mode>/NNNN.csv` + `mic/<mode>/NNNN.wav` + sidecar. Map modes → classes (`top→up`, `bottom→down`, `slide_*→slide`). md5-dedupe. QC drops: mic coverage < 95 %, IMU rate < 300 Hz, tap dump with no jerk peak within ±150 ms of the trigger. Cache per event: IMU on the 400 Hz **zero-order-hold grid** (as v9/Unity `Extract()`), mic int16 16 kHz, impact/onset time, session/phone. Streams are cached as trigger contexts (like v9's cache) | `cache_v10/events.npz` (+ `.pkl`); table of counts per class × session × phone; dropped-file list |
| **P2.1 IMU↔mic clock offset** | Per phone: for each tap, impact time `t_i` = jerk peak; mic onset `t_m` = first 10 ms frame with band ratio > 5× floor within ±100 ms. Offset = median(`t_m − t_i`); report IQR. Apply as a constant shift to the mic timeline | Offset ± IQR per phone. If IQR > 10 ms the shift is not stable → keep ±IQR timing-jitter augmentation and record it in the README |
| **P2.2 Windowing** | Define trigger-aligned windows (§3.1). Tap: end = impact + U[40,100] ms (nominal 60). Slide: end = onset + `slide_delay` ± 25 ms (default 150). Negatives: end = the trigger's nominal delay | Unit tests: slice identical to a hand-computed window; no window reads outside the dump |
| **P2.3 Features** | Implement §3.2 in torch + NumPy twin | Parity test torch ↔ NumPy ≤ 1e-5; STFT checked against `scipy.signal.stft`; shape/MAC report |
| **P2.4 Model + smoke run** | `TapGRU` (§3.3), 1-fold 8-epoch smoke run, overfit test on 32 events (loss → ~0) | Smoke log; MAC/param report vs Plan.md table |
| **P2.5 Training recipe** | v9 recipe (AdamW + Muon on recurrent matrix, EMA 0.995, cosine LR, label smoothing 0.05, grad-clip 1, early stop on val balanced accuracy) + new augmentations (§4.1); time one epoch on CPU and on GPU if present | Epoch time table. Features are computed on the fly (augmentation acts on raw signals) |
| **P2.6 Ablation screen** | Matrix in §4.2, 2 folds × 1 seed, same folds for all rows | Interim table sent to you before the confirm stage |
| **P2.7 Confirm + final** | Top 2 → 5 folds × 2 seeds → operating point (floor/threshold) chosen on OOF → fit final on all dev data with the median best epoch → **test used once** | `confirm_*.json`, `final_*.json`, confusion matrices |
| **P2.8 Export + parity** | v10 `.bytes` + NumPy reference forward | Torch ↔ NumPy max abs diff ≤ 1e-4 on 200 held-out windows (v9 achieved 5.3e-6 C#↔PyTorch) |
| **P2.9 Server script** | `Mark/server_tapnet_v10_cpu.py` (§5) | Replay test G5 + live run notes |
| **P2.10 Docs** | `README_v10.md`: results, how to run, export format, known limits, what Phase 3 must do | — |

## 3. Design

### 3.1 Trigger-aligned windows (T = 32 frames × 10 ms = 0.32 s)

```
window end t_e  =  tap:   impact + 60 ms (training jitter 40–100 ms)
                   slide: onset  + 150 ms (training jitter 125–175 ms; sweep 100/125/150/175)
window covers [t_e − 0.32 s, t_e];  frame k covers (t_e − 0.32 + 10k, t_e − 0.32 + 10(k+1)] ms
raw data needed:  IMU 141 samples @400 Hz (128 + 12 STFT left context + 1 for the difference)
                  mic 5216 samples @16 kHz (5120 + 256 − 160 STFT context, +1 pre-emphasis)
```
Runtime triggers (same definitions as in Phase 1 for slides): **tap** = server FFT-area trigger *or* the v9
`PeakDetector` port (`tapnet_v9.data.detector_triggers`), both replayed offline so the choice is measured;
**slide** = mic-led detector with a *candidate* output as soon as `r > R_HI` has held for `T_on` (100 ms).
Slides take priority: while a slide is active, tap triggers are suppressed; after a decision, a cooldown of
260 ms (tap) / 600 ms (slide).

### 3.2 Features per frame, D = 232

**Derivative** and **complex spectrum** for both streams; phase is kept in shift-safe forms (Plan.md D3).

| Group | Dim | Definition |
|---|---|---|
| IMU jerk stack | 24 | `d[n] = R[n+1] − R[n]` for accel (g) and gyro (rad/s) on the 400 Hz grid, divided by the robust per-channel training scale; the 4 new samples of each 10 ms frame are stacked (6 ch × 4). **Signed**, so absolute direction is preserved |
| IMU STFT | 144 | per channel, the 16 samples ending at the frame end, mean removed, Hann, rFFT, bins 1…8 (25…200 Hz). Features per bin: `log1p(|X|/s_b)`, `g·cos φ`, `g·sin φ` with `g = |X|/(|X|+ε_b)`. Because windows are trigger-aligned, absolute phase is stable and encodes the sign of the motion on each axis (a +x and a −x impulse have the same `|X|`, opposite `φ`). Default transform input: raw (same definition as the server's live FFT plot); ablation: derivative |
| Mic band log-power | 32 | mic ÷ per-channel noise floor (from the sidecar/tracker), **pre-emphasis** `y[n] = x[n] − 0.97 x[n−1]` (the "derivative" of audio), STFT n_fft = 256 (16 ms), hop 160, Hann; power summed into 16 log-spaced bands 200 Hz–7.8 kHz; `log(P_b + ε)` for L and R |
| Mic inter-channel coherence | 32 | per band `C_b = Σ_k L_k·conj(R_k) / sqrt(P_L,b·P_R,b + ε)`; features `Re C_b`, `Im C_b`. Shift-invariant (insensitive to where the click falls in the frame), bounded by 1, automatically down-weights noise-like bands where phase is meaningless, and carries the L-vs-R time-of-arrival (direction) cue |

The mic ILD (level difference) is already available to the network as the difference of the two log-power groups.
Per-channel floor normalisation removes the measured 1.6–2.4× R/L gain mismatch.

### 3.3 Network (GRU only)

```
x (B, 32, 232)  → fixed per-group scaling (buffers) → LayerNorm → Linear(232→48) → GELU
                → BiGRU(48 → 48, 1 layer)                      # alt: uni GRU 64 (config B)
                → attention pooling (Linear→tanh→Linear, 32)   # as v9
                → LayerNorm(96) → Linear(96→64) → GELU → Dropout(0.2) → Linear(64 → n_cls)
```
≈ **49 k params, 1.35 M MACs** (Plan.md table). No MLP branch. The STFTs are fixed transforms inside the
module graph (DFT-basis convs or `torch.stft` in training, FFT in the NumPy twin), so the exported model takes
raw windows and the C# port needs only: FFT (16 and 256 points), band sums, GRU, linear, LayerNorm, GELU.

## 4. Training and selection

### 4.1 Sampler and augmentation

* Class-balanced over events; every tap class, `slide`, and (if enabled) `none` windows from stream triggers.
* **IMU** (v9): gain 0.5–1.6×, ±5° tilt on accel + gyro vectors, noise at the measured sensor σ.
* **Mic:** common gain ±10 dB; **independent per-channel gain only ±1.5 dB** (larger values would destroy the level-difference direction cue); additive **stereo noise snippets** from the `stream_*` bank at 5–30 dB SNR (stereo is kept so the noise keeps its own coherence); pre-emphasis fixed.
* **Cross-stream:** IMU↔mic time shift ±10 ms (≥ the P2.1 IQR), modality dropout p = 0.05 per stream.
* Optional, off by default: L↔R swap + label `left↔right` swap + IMU x-flip (only if the phone layout is symmetric — test, do not assume).

### 4.2 Ablation matrix (screen = 2 folds × 1 seed; confirm = top 2 × 5 folds × 2 seeds)

| Row | Question it answers | Variant |
|---|---|---|
| R1 | Reference | v9 hybrid (BiGRU + MLP), IMU only, W = 120, *retrained on the new data* |
| R2 | **Is the MLP useless? (D1)** | same inputs as R1, GRU only |
| R3 / R4 | Does phase help the IMU? | v10 IMU-only: jerk + log-mag / + `cos,sin` |
| R5 / R6 | Does phase help the mic? | mic-only: band log-power / + coherence |
| R7 | **v10-A**, everything fused | default |
| R8 | Uni vs bi | uniGRU64 (B) |
| R9 | Frame rate | 50 Hz (C) / 200 Hz (E) |
| R10 | Latency vs accuracy for slides | `slide_delay` ∈ {100, 125, 150, 175} ms |
| R11 | **Is `none` needed?** | 6 vs 7 classes (D4) — compared on false fires/min on the stream negatives at equal hit rate |
| R12 | STFT input | raw vs derivative |

Selection rule: highest CV macro-F1 among configs with MACs ≤ 1.5 M and p95 desktop time ≤ 8 ms; ties → smaller
model. Everything is selected on the dev set; the test sets are touched once.

### 4.3 Splits (v9 methodology + one stricter test)

* **Test-A:** 15 % of files, stratified by class × session/phone (as v9).
* **Test-B:** whole held-out session(s) — and, if a second phone exists, that phone — never seen in training or CV. This is the number that predicts real-world behaviour; Test-A alone leaks room/background similarity.
* Remaining dev files: grouped 5-fold CV by file, stratified by class × (session, phone).

### 4.4 Metrics (all with n shown; bootstrap 95 % CI over events)

* Window level: macro-F1, per-class recall, balanced accuracy; **confusion matrix** with focus on left↔right, up↔down, tap↔slide.
* Event level (as v9): replay the trigger on each dump and on the streams → **event hit rate** and **accepted false/wrong per minute**; operating point chosen by `hit − λ·false/min` with a false-rate cap, like v9; report **per-trigger detector ceiling** (v9: 89.8 % of taps at 300 m/s³).
* Slide: precision and recall at the operating point; slide false fires/min on `speech_tv`, `walking`, `idle_hand` streams.
* Light/medium/hard taps (v9 reference: 0.78 / 0.92 / 0.96) if tap strength is recoverable from jerk magnitude.
* Cost: MACs, params, desktop single-thread p50/p95 for features and forward separately.

## 5. `Mark/server_tapnet_v10_cpu.py`

Copy of `server_fft_microphone_stereo_slide.py` (so it inherits the protocol, FFT view, noise-floor tracker and slide
detector) with recording replaced by live inference:

* **Pipeline:** `receive_connections` → event queue → ring buffers (IMU timestamps → 400 Hz ZOH grid; mic 16 kHz) → trigger engine (tap and slide, §3.1) → **inference worker thread** (`torch.set_num_threads(1)`, `inference_mode`; `--backend numpy` runs the exported reference instead, so the C# path is exercised) → decision logic (priority, cooldowns, probability threshold) → overlay + console + CSV log.
* **Display:** keeps the FFT panels; adds a banner with the last class, probability, trigger type, and a mini bar chart of the 6 probabilities; mic ratio trace and detector state.
* **Latency honesty:** logs, per decision, (a) *compute* time (features, forward) and (b) *data-time latency* = decision data-timestamp − event onset/impact timestamp. Wall-clock arrival delay (TCP + the app's mic chunking, up to ~100 ms) is reported separately and is **not** counted as algorithmic latency.
* **Tooling:** `--model`, `--threshold`, `--backend {torch,numpy}`, `--headless`, `--log-csv`; key **`w`** = "that was wrong": dumps the last window + its probabilities to `recordings/hard_examples/` (same pair format, sidecar `predicted`, `corrected` mode set by the current hotkey) for the next training round.
* **Replay test (G5):** `fake_phone.py` streams held-out dumps (and the stream recordings) into the server; compare decisions with the offline pipeline.

## 6. Export (for Phase 3)

`tapnet_v10.bytes` in the v9 style (little-endian arrays with int32 length prefixes), header version 10: window/frame
constants, band edges, STFT windows, per-group scales, GRU/attention/head weights, thresholds, class list.
`export.py` includes a NumPy forward identical to what a C# port must do and the parity test. The Unity port
(`TapInference.cs`, a `.bytes` parser, FFT code) is deliberately left for Phase 3.

## 7. Acceptance gates

| Gate | Criterion |
|---|---|
| G1 Features | torch ↔ NumPy ≤ 1e-5; STFT matches `scipy.signal.stft` |
| G2 Training sanity | Overfits 32 events; smoke run completes; screen rows reproducible within seed noise |
| G3 Quality | Fused (R7) ≥ best IMU-only row on CV macro-F1, and **no worse on left↔right / up↔down confusions**; slide precision and recall ≥ **0.90** at the operating point on out-of-fold data; Test-B reported next to Test-A. Targets are provisional until I have seen the data volume; v9's 0.894 hit rate is only comparable on the IMU-only rows |
| G4 Runtime | ≤ 1.5 M MACs; desktop single-thread features + forward p95 ≤ 8 ms; algorithmic latency on the server replay ≤ 80 ms (tap) / ≤ 160 ms (slide) |
| G5 Server | Replay of held-out dumps through `server_tapnet_v10_cpu.py` agrees with the offline predictions on ≥ 99 % of events (differences explained: float/timing) |
| G6 Honesty | README states what was *not* measured: phone CPU time, real Android audio latency, other phones |

## 8. Decisions I will bring back to you

1. R2 outcome — if GRU-only is within noise of the hybrid, D1 is confirmed; if the hybrid is clearly better on IMU-only, I report it and you decide.
2. R11 — whether `none` ships.
3. Slide decision delay vs accuracy (R10) against the 200 ms budget.
4. Which tap trigger (FFT vs `PeakDetector`) gives the better ceiling/false-rate trade-off.
5. Whether a second phone's result is good enough to claim cross-device behaviour (otherwise the README says "single phone").

## 9. Risks

| Risk | Mitigation |
|---|---|
| Few events → unstable CV | Bootstrap CIs, session-grouped splits, small model, report n |
| Mic coherence is phone-layout specific | Phone recorded per session; Test-B on a second phone if available; claim only what was tested |
| Augmented noise mixing inflates apparent robustness | Noise bank comes from *training* sessions only; Test-B sessions are excluded from the bank |
| Slide at 150 ms is too early for a clean decision | R10 sweep; fallback = longer delay with explicit latency cost, or a streaming confirm step |
| Server-side timing ≠ phone timing | Report compute and data-time latency separately; Phase 3 measures on the phone |

## 10. Commands (mirrors v9)

```bash
cd AI                                    # project root of the v9 setup
.venv/bin/python Mark/tools/check_dataset.py Mark/recordings
.venv/bin/python train_tapnet_v10.py --stage prep
.venv/bin/python train_tapnet_v10.py --stage all --quick --device cpu       # smoke test
.venv/bin/python train_tapnet_v10.py --stage all --device cuda               # full run, logs in logs/
.venv/bin/python Mark/server_tapnet_v10_cpu.py --model export_v10/tapnet_v10.pt
```
Extra dependency over v9: `scipy` (already needed by the Phase 1 tools).
