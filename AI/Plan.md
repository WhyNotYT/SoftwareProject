# TapNet v10 — master plan

**Goal.** Replace the v9 peak-gated hybrid (BiGRU + MLP, IMU only) with **tapnet_v10**: a small **GRU-only**
network that fuses the 400 Hz IMU with the live **16 kHz stereo microphone**, is trained on the **signal
derivative + complex FFT (magnitude *and* phase)**, adds a **`slide`** class, runs on a smartphone CPU in
**< 200 ms**, and is first tested by running on the **server CPU** instead of Unity.

| Phase | File | Ends with |
|---|---|---|
| 1 | [`Plan_tapnet_v10_1.md`](Plan_tapnet_v10_1.md) — slide-capable recording server, calibration tools, **data collection request** | **STOP: you collect data** |
| 2 | [`Plan_tapnet_v10_2.md`](Plan_tapnet_v10_2.md) — `tapnet_v10` features/model/training, `server_tapnet_v10_cpu.py` | model + server demo + `README_v10.md` |
| 3 (later, not planned in detail) | C# port + on-phone benchmark in Unity | out of scope here |

Order of work: **Phase 1 implementation → you collect data → Phase 2 design/implement/train.**
Nothing in Phase 2 starts before the data in §"Handoff" of Phase 1 exists, because the 8 recordings that exist
today cannot train or even validate a 6-class model.

---

## 1. What the project contains today (measured, not assumed)

| Item | Finding | Source |
|---|---|---|
| **v9 model** | Peak-gated; 400 Hz window W=120 (0.30 s) of accel+gyro → 12 channels (first difference + mean-removed raw); **BiGRU(48) + attention ‖ MLP(128)** → head; 5 classes, no `none`; **160 k params, 2.58 M MACs**, ~8 ms/window desktop CPU | `README_v9.md`, `tapnet_v9/model.py` |
| **v9 result** | test event-hit 0.894 @ 0.56 false/min (250 m/s³, thr 0.20); shipped 350/0.80 ≈ 0.81–0.82 hit / ~0.1 false/min; window acc 0.94 | `README_v9.md` |
| **Was the MLP ever shown to be useless?** | **Not in the logs.** Every config in the 18 log JSONs that record model configs has `use_mlp: true` (0 occurrences of `false` in all 23); the only MLP experiment varied its *width* (m64 vs m128: macro-F1 0.9231 vs 0.9236). Consistent with your view, but a GRU-only run was never made → Phase 2 runs it as an explicit ablation | `logs/*.json`, `tapnet_v9_screen_*.log` |
| **v9 data** | 587 unique IMU-only CSVs (4 phones), **no microphone**. The training data itself is *not* in the archive (only logs) | `README_v9.md`, archive listing |
| **Server today** | TCP server; tap trigger = FFT of last 0.1 s of accel (high-band area > 15 **and** ratio > 15 %, one fire per continuous interval). Dump = IMU −50…+50 ms, mic **0…+400 ms after the trigger**; history 1.0 s | `Mark/server_fft_microphone_stereo.py` |
| **New recordings** | **Only 8 files**: `right` ×2, `up` ×2. CSV = 41 accel + 41 gyro @ 402 Hz + 10 mag @ 100 Hz over **0.099 s**; WAV = 16 kHz stereo int16, 0.4 s. No marker rows, so the v9 loader cannot read them | `Mark/recordings/fft/…` |
| **SlideExamples** | Old format: 5 s clips, **192 kHz** stereo, countdown markers (3,2,1,**0**,−1 at ≈0.02/0.9/1.9/2.9/4.9 s). 10 CSV + 10 WAV but only **9 complete pairs** (`7` has no WAV, `17` has no CSV) | `Mark/SlideExamples/` |

### Why the current server records slides badly (replayed on the 10 slide CSVs)

1. **Wrong detector for the event.** The existing FFT detector fired **23 times in 10 files** (1–8 per file); only **5 of the 23** fall within −0.3…+0.5 s of the slide (marker 0), in 4 of 10 files. It fragments one slide into several dumps and fires on unrelated hand motion.
2. **The IMU barely sees slides.** High-passed (>30 Hz) accel RMS during the slide is only **0.3×–13×** the quiet level (median ≈ 1.9×; 3 of 8 files < 1.5×); gyro 0.6×–3.6×. Peak jerk during the slide was below the shipped 350 m/s³ in 5 of 9 pairs. A slide is **not an impulse**.
3. **The microphone sees them clearly.** In the 1–7.5 kHz band, 9 of 10 recordings contain one burst of **0.27–0.57 s** at **17–83×** the noise floor, vs **≈20 ms** (two 10-ms frames above 3× floor; the `right` taps show a second 20 ms click ~60 ms later) for the four new tap WAVs. Duration in the mic band is the cleanest tap/slide separator we have.
4. **Capture window is too short and starts too late.** The mic dump starts *at* detection (no pre-roll) and ends 0.4 s later; IMU is only ±50 ms. A slide's onset precedes any detection and its length varies.
5. **Cooldown/arming.** Derivative mode re-arms after 10 samples (25 ms) → fragments; FFT mode re-arms whenever the condition flickers.

### Other facts that shape the design

* **Mic channels are not gain-matched**: the R-channel noise floor is ≈ 1.6–2.4× the L-channel floor in all 9 pairs → per-channel normalisation is mandatory.
* **IMU ↔ mic timing is unverified.** In the new tap WAVs the click appears 10–40 ms *after* the server's detection time, so either the audio timestamps lag or the FFT trigger fires early. It must be measured and corrected before fusing the streams (Phase 2, step 1).
* The stereo level difference looks informative (R ≫ L on both `right` taps, 5–6×) but **n = 2 per class** — a hint, not evidence.
* `MIC_CHUNK_DURATION_MS = 100` is declared but never used; the chunk cadence is set by the Android app, which is **not in the archive**. So the server-side stage adds up to ~100 ms of audio arrival delay that the phone will not have; Phase 2 reports compute latency and data-time latency separately.

---

## 2. Design decisions (and how each is checked)

| # | Decision | Rationale | How it is verified |
|---|---|---|---|
| D1 | **GRU only** (drop the MLP) | Your hypothesis; saves ~0.1 M MACs and a branch to port. Never tested in v9 | Ablation on identical folds: v9-hybrid vs GRU-only (Phase 2, step 6) |
| D2 | **Inputs = signed derivative + complex STFT** for IMU *and* mic | Derivative keeps absolute sign; STFT gives frequency structure | Ablation: derivative only → + log-mag → + phase |
| D3 | **Phase is used**, in a form that survives timing jitter: IMU = `cos φ, sin φ` of trigger-aligned STFT, gated by magnitude; mic = **inter-channel complex coherence** (shift-invariant, bounded, magnitude-weighted) | Magnitude-only spectra are identical for +x and −x; a single channel's phase of noise-like audio is meaningless, the L-vs-R phase is the direction cue | Direction confusions (left↔right, up↔down) with vs without phase |
| D4 | **Classes: `left, right, up, down, front, slide`**; `none` decided by measurement | v9 found `none` hurt IMU taps, but an *audio* slide trigger will also fire on speech/handling, which a softmax threshold may not reject | 6-class vs 7-class on out-of-fold negative streams (false fires/min at equal hit rate) |
| D5 | **Gated, not always-on**: tap trigger → decide at impact+60 ms; slide trigger → decide at onset+≈150 ms | Same reasoning as v9: cheap trigger, model runs once per event, CPU/battery friendly | Latency sweep of slide decision delay {100,125,150,175} ms |
| D6 | **Frame the model at 100 Hz, T = 32 frames (0.32 s)**; frames carry stacked 400 Hz derivative samples | Keeps 400 Hz detail but a 32-step GRU instead of 120 | MACs table below; frame-rate ablation (50/100/200 Hz) |
| D7 | **Target ≈ 1.35 M MACs / ≈ 49 k params** (v9: 2.58 M / 160 k) | Budget in §3 | Measured desktop single-thread time (Phase 2); phone time later |
| D8 | **SlideExamples = calibration/dev only**, not training data, until ≥ 100 new slides exist | 192 kHz + different capture path ⇒ possible domain gap; only 9 pairs | Replay + a domain-gap check once new data exists |
| D9 | **Evaluation like v9** (15 % untouched test, grouped 5-fold CV, test used once) **plus** a whole-session hold-out | Near-duplicate sessions leak background noise otherwise | Split report in the training log |

Candidate budgets (same counting convention as `tapnet_v9/model.py:model_macs`, computed with a script; no
torch available in this sandbox, so **no timing was measured**):

| config | frames T | per-frame D | GRU | MMACs | kparams |
|---|---|---|---|---|---|
| v9 (reference) | 120 | 12 | BiGRU48 + MLP128 | 2.58 | 160 |
| **v10-A (default)** | 32 | 232 | BiGRU48 | **1.35** | **49** |
| v10-B | 32 | 232 | uniGRU64 | 1.11 | 40 |
| v10-C | 16 | 232 | BiGRU48 | 0.68 | 49 |
| v10-D | 32 | 232 | BiGRU64 | 1.87 | 68 |
| v10-E | 64 | 232 | BiGRU48 | 2.69 | 49 |
| IMU-only / mic-only ablations | 32 | 168 / 64 | BiGRU48 | 1.25 / 1.09 | 46 / 41 |

D = 24 (stacked jerk) + 144 (IMU STFT: 6 ch × 8 bins × {log-mag, cos, sin}) + 64 (mic: 2×16 band log-power +
16 bands × {Re, Im} coherence). The STFT front-end adds only ≈ 0.36 M flop-equivalents (rough).

---

## 3. Latency budget (< 200 ms, event → class)

| Stage | Tap | Slide |
|---|---|---|
| Trigger fires | ≈ 5–10 ms after impact | audio ratio held ≥ T_on after onset |
| Wait for post-event context | to impact + 60 ms | to onset + **≈150 ms** (tunable 100–175) |
| Features (STFT, bands) | ≤ 3 ms desktop | ≤ 3 ms desktop |
| GRU forward | ≤ 5 ms desktop (v9: ~8 ms at 2.58 M MACs) | same |
| **Algorithmic total (desktop)** | **≈ 70–80 ms** | **≈ 155–160 ms** |
| Phone CPU (compute assumed 2–3× slower than desktop — **unverified**) | ≈ 85–95 ms | ≈ 165–175 ms |
| Not included | Android audio-capture buffer (unknown, typically tens of ms), Unity frame time | same |

The slide path is the tight one: the 200 ms limit leaves only ~25–35 ms of slack before audio-buffer latency, so the slide decision
delay is a *tuned* parameter, and the phone's real audio latency must be measured in Phase 3. If it does not
fit, fall back to deciding slides earlier (100–125 ms) at some accuracy cost; the sweep quantifies that cost.

---

## 4. New files (planned)

```
Mark/server_fft_microphone_stereo_slide.py   Phase 1  copy of the stereo server + slide detector/dumper
Mark/tools/calibrate_slide_detector.py       Phase 1  offline replay/tuning on SlideExamples + new dumps
Mark/tools/fake_phone.py                     Phase 1  streams recorded CSV/WAV to the server over TCP (headless test)
Mark/tools/check_dataset.py                  Phase 1  counts, coverage, per-class/per-session table for the collected data
tapnet_v10/{__init__,data,features,model,export,infer}.py                         Phase 2
train_tapnet_v10.py                          Phase 2  same stages as v9: prep / screen / confirm / final / all
Mark/server_tapnet_v10_cpu.py                Phase 2  slide server + live NN inference on server CPU
README_v10.md                                Phase 2
```
The original `server_fft_microphone_stereo.py` and `tapnet_v9/` are left untouched.

## 5. Open questions (defaults are used unless you say otherwise)

1. **Phones.** Which phone(s) will you record with, and do you have a second one? (Default: one main phone + a second phone for a cross-device check if available.)
2. **Which tap trigger ships?** The Unity `PeakDetector` (jerk, used by v9) or the server's FFT-area detector? (Default: record with the existing FFT trigger at its current thresholds, save wide windows, and replay *both* triggers offline so the choice is data-driven.)
3. **Slide direction.** Treated as one direction-agnostic `slide` class; side of the cardboard is kept as metadata (`slide_left`, …) so a split into sub-classes stays possible. OK?
4. **Android app.** Its source is not in the archive. The plan changes no protocol strings (`TAP_DETECTED`, `SAMPLE_SAVED`, …) so no app update is needed. Tell me if you want a distinct slide acknowledgement on the phone.
5. **Old v9 training data** (587 IMU-only CSVs): do you still have it? It could pre-train the IMU path with the mic masked out. Default: not used.

## 6. Risks

| Risk | Mitigation |
|---|---|
| ~1 k events is small for a fused model → overfitting to a room's noise | Session-grouped splits, noise-bank + gain + timing augmentation, small model, modality dropout |
| IMU↔mic clock offset | Measure per phone from taps; store as a constant; ±10 ms jitter augmentation |
| Mic layout differs per phone (L/R meaning, gain) | Per-channel normalisation; second-phone test; document the phone in every session |
| Slide trigger fires on speech/TV | `none` ablation; speech/TV in negative streams; optional IMU corroboration flag |
| 200 ms is tight for slides | Tunable decision delay + measured sweep; Phase 3 phone benchmark |
| Detector ceiling (v9: 89.8 % of taps at 300 m/s³) | Phase 2 replays both triggers and reports ceiling per trigger |
