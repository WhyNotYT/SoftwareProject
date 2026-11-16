# Phase 1 — slide-capable recording server and data collection

Part of [`Plan.md`](Plan.md). Phase 2 is [`Plan_tapnet_v10_2.md`](Plan_tapnet_v10_2.md).

**Objective.** (a) A copy of the stereo server that **detects and dumps whole slides** reliably, and records all
other classes with windows wide enough for v10. (b) Tools to test it without a phone. (c) A concrete
**data-collection request** for you. Phase 1 ends when the data exists; Phase 2 does not start before that.

**Non-goals.** No NN here. The original `server_fft_microphone_stereo.py` is not modified. No Android changes.

---

## 1. Deliverables

| ID | File | What |
|---|---|---|
| 1.1 | `Mark/server_fft_microphone_stereo_slide.py` | The new server (copy of the original + changes below) |
| 1.2 | `Mark/tools/calibrate_slide_detector.py` | Offline replay of the slide detector (and of the old FFT tap detector) on SlideExamples/new dumps; prints a per-file table and suggests thresholds |
| 1.3 | `Mark/tools/fake_phone.py` | TCP client that streams a recorded CSV + WAV in the phone's protocol (resamples 192 kHz → 16 kHz) so the server is testable headless |
| 1.4 | `Mark/tools/check_dataset.py` | Audits `Mark/recordings`: counts per class/session/phone, mic coverage, missing pairs, duration histograms |
| 1.5 | Pilot, then full data collection | See §5–6 |

## 2. Server changes (1.1)

Everything not listed stays as in the original (TCP protocol, `MIC,…` base64 chunks, `REMOVE_LAST`, paired
CSV/WAV with a shared ID, atomic temp-file publish, matplotlib FFT view).

### 2.1 Slide detector — microphone-led

Evidence (Plan.md §1): slides are loud and long in the mic, weak in the IMU. Spec (all numbers are **starting
values to be calibrated in 1.2 on SlideExamples and then on the pilot**):

```
every 10 ms (160 samples @16 kHz), per channel c in {L,R}:
    e_c  = RMS of 1.0–7.5 kHz band-pass (4th-order Butterworth, SOS, streaming)
    f_c  = noise floor = 20th percentile of e_c over the last 5 s, excluding frames inside an event
    r    = max_c ( e_c / f_c )                      # per-channel ratio, so the 1.6–2.4x L/R gain mismatch cancels

state machine:
    IDLE    -> ACTIVE   when r > R_HI (3.0)         # onset time = this frame (minus 1 frame)
    ACTIVE  -> ACTIVE   while r > R_LO (2.0), gaps of <= 2 frames (20 ms) are bridged
    ACTIVE  -> END      when r <= R_LO for HANG (120 ms)
    on END: duration = end - onset
        MIN_DUR (250 ms) <= duration <= MAX_DUR (2.5 s)  -> emit SLIDE event
        duration < MIN_DUR                               -> counted as "rejected_short" (taps, clicks, bumps)
        duration > MAX_DUR                               -> counted as "rejected_long" (talking, music, fan)
    then LOCKOUT (400 ms) before IDLE may re-arm
```

* Why these numbers: slide bursts in the examples are 0.27–0.57 s; tap clicks are ≈ 20 ms; 3× the floor is the rule used in the analysis. `MIN_DUR` sits just under the shortest slide, so the pilot will tell us if it must come down.
* **IMU corroboration is recorded, not enforced**: accel>30 Hz RMS ratio and gyro RMS ratio over the event are stored in the sidecar. Enforce it only if the pilot shows speech/ambient false dumps, because the IMU ratio was < 1.5× in 3 of 8 example slides and would reject real ones.
* The slide detector runs **only in slide modes**; the FFT tap detector runs **only in tap modes**. No cross-triggering inside a slide.
* The **noise-floor tracker runs in every mode** (taps and streams too) and its per-channel floors are stored in each sidecar: Phase 2 divides the mic by them, so training and runtime normalise identically.

### 2.2 Event-based capture (slides) and wider windows (taps)

| | Original | New |
|---|---|---|
| Tap IMU window | −50…+50 ms around trigger | **−400…+200 ms** (v10 needs 0.32 s ending up to +100 ms after the impact, plus room to replay detectors) |
| Tap mic window | 0…+400 ms (no pre-roll) | **−400…+400 ms** |
| Slide IMU + mic | n/a | **onset − 400 ms … end + 300 ms**, one file per slide, up to MAX_DUR + 0.7 s |
| `HISTORY_SECONDS` | 1.0 | **5.0** (must exceed the longest capture) — keep the existing guard that checks this |
| History container | list rebuilt on every sample (O(n)) | **`collections.deque`** with popleft; with 5 s of history the original pattern would be ~5× slower |

A slide capture is "pending" until both streams reach `end + 300 ms` (the existing `save_ready_captures`
readiness logic, generalised to variable windows). Coverage < 99 % of the mic window is reported and stored.

### 2.3 Modes, sidecar metadata, streams

* **Modes** (folder names, selectable by **hotkeys in the plot window** so the server need not be restarted):
  `left, right, up, down, front` (taps); `slide_left, slide_right, slide_up, slide_down, slide_front`
  (all map to class `slide`; the suffix = which side was slid along); `stream_<scene>` (see below).
  Aliases `top→up`, `bottom→down` are accepted by the trainer.
* **Sidecar** `…/motion_sensors/<mode>/NNNN.json` next to the CSV, written atomically with the pair:
  `schema_version, session, phone, operator, mode, class, trigger ("tap_fft"|"slide_audio"), t_detect_ns, t_onset_ns, t_end_ns, imu_window_ns, mic_window_ns, mic_coverage, imu_rate_hz, detector_params, floors{L,R}, imu_corroboration{accel_hp_ratio,gyro_ratio}, notes`.
  `SESSION` and `PHONE` are constants at the top of the script (the trainer splits and stratifies by them).
* **Stream mode** (`stream_<scene>`): no triggers; writes continuous 60 s chunks of IMU + mic to
  `recordings/stream/<scene>/NNNN.{csv,wav}` plus a sidecar. This is the source of **negative data** and of the
  **false-fires-per-minute** metric (the metric v9 was selected on). Scenes: `idle_hand`, `walking`, `speech_tv`, `wear_on_off`, `table_noise`.
* **Protocol strings unchanged** (`TAP_DETECTED`, `SAMPLE_SAVED`, `SAVE_FAILED`, `TAP_REMOVED`, …); slide dumps reuse them so the unmodified app keeps working. `REMOVE_LAST` removes the last *pair incl. sidecar* in the current mode.
* **Headless mode** (`--headless` → matplotlib `Agg`, no window) for `fake_phone.py` tests and CI-style checks.
* Live view: the existing FFT panels plus a **mic band-energy ratio `r` trace with R_HI/R_LO lines** and the detector state, so thresholds can be tuned by eye; periodic console line `slides saved / rejected_short / rejected_long`.

## 3. Calibration tool (1.2)

1. **Legacy loader**: reads `tap_slide_N.csv/.wav`, resamples 192 kHz → 16 kHz with an anti-alias polyphase filter (factor 12), cuts the first 0.4 s (audio-start artefact seen in the examples), reports marker-0 time.
2. **Replays** the slide detector (the same class the server uses — imported, not re-implemented) and the *old* FFT tap detector.
3. Prints per file: events found, onset/duration, distance to marker 0, plus summary: **slides found within ±0.5 s of marker 0**, **fragments per slide**, **rejected_short/long counts**.
4. Sweeps `R_HI × MIN_DUR × HANG` and writes the table; on the new dumps it also reports per-class trigger rates (e.g. how many tap dumps would also have fired the slide detector → must be 0).
5. Known limitation, stated in its output: only 9 pairs, one session, 192 kHz source, so the numbers are a **sanity check, not a performance claim**.

## 4. Tests (no phone needed)

| Test | Pass criterion |
|---|---|
| T1 Calibration replay on 10 slide WAVs | Slide events found in **≥ 8 of 10** around marker 0 (slide_2 had no burst ≥ 0.27 s in my analysis — inspect it, don't force it), **exactly 1 event per slide** (old detector: 1–8), spurious events listed |
| T2 Tap WAVs (new recordings) | **0** slide events on all 4 |
| T3 `fake_phone.py` → server (headless) with a slide pair | Exactly one dump; mic coverage ≥ 99 %; dump spans onset−400 ms … end+300 ms; sidecar fields filled |
| T4 `fake_phone.py` with a tap pair in a tap mode | Dump with IMU −400…+200 ms, mic −400…+400 ms |
| T5 Unit tests for the variable-window extractor | Zero-fill gaps, overlapping chunks, chunk boundaries inside the window |
| T6 `REMOVE_LAST` | Removes CSV + WAV + sidecar together; ID numbering stays consistent |
| T7 Original server unchanged | `diff` against the archive copy is empty |

## 5. Pilot (≈ 10 min of your time, recommended before the bulk collection)

Goal: catch a mis-tuned slide detector *before* you record 150 slides with it.
Record **20 slides** (any sides), **10 taps per tap class** (50), and **2 minutes of `stream_idle_hand`**,
with the server on `PHONE`/`SESSION=pilot`. I then run `check_dataset.py` + `calibrate_slide_detector.py` on it
and retune thresholds (expected outcome: one adjusted threshold set; you re-run only if the detector missed
slides). Skip this only if you are happy to risk re-recording.

## 6. Data-collection request (**the hand-off**)

> **STOP — your turn.** Please record the data below with `server_fft_microphone_stereo_slide.py`, then send me
> `Mark/recordings/` (zip) and the answers to the questions at the end.

**Minimum / target counts** (v9 had 87–136 per class; with 5-fold CV + a 15 % test split we want ≥ 20 per class per fold):

| Data | Min | Target | Notes |
|---|---|---|---|
| `left`, `right`, `up`, `down`, `front` taps | 100 each | **150 each** (750) | main phone |
| `slide_*` (class `slide`) | 100 | **150** (≥ 25 per side) | both directions, mix speeds |
| Second phone, same classes | 30 per class | 50 per class | enables a cross-device test |
| `stream_*` negatives | 8 min | **15 min** total | idle_hand, walking, speech_tv, wear_on_off, table_noise |

**Variation matters more than raw count.** Spread each class over **≥ 3 sessions** (different day or room,
re-seat the phone between sessions — set a new `SESSION` string each time) and vary:

* **Taps:** light / medium / hard (v9's light taps were its weakest group: 0.78 vs 0.96 hard), index vs thumb finger, position along the side, headset on the face vs held in the hand.
* **Slides:** direction (both ways along the side), speed (slow/fast), pressure, fingertip vs nail, one vs two fingers, start/stop at different points, with and without a tap right before/after (do not label those as slide *and* tap — if a tap leaks in, press the app's remove-last).
* **Environment:** mostly quiet, ≈ 20 % with TV/music/talking in the room, some with fan/AC. Do **not** talk during slide/tap sessions unless it is the `speech_tv` stream.
* **Pace:** ~1 event per 1.5–2 s (a slide needs 400 ms lock-out + 300 ms post-roll), watch the console counter, and remove-last any miss-labelled event immediately.

**Acceptance of the data (I check with `check_dataset.py`):** per-class counts vs table; every WAV has a CSV and
sidecar; mic coverage ≥ 99 % in ≥ 98 % of files; ≥ 3 sessions per class; slide `rejected_short` ratio reported (a very high ratio means the slide threshold is wrong, not that you slid badly).

**Questions to answer with the data:** (1) phone model(s) and how the phone sits in the cardboard (which edge the bottom mic faces); (2) did you ever hit the app's remove button, and which sessions had anything odd (TV on, someone talking, loose cardboard)? (3) answers to Plan.md §5 if you want to change a default.

## 7. Phase-1 exit criteria

* T1–T7 pass (or each failure is explained in the hand-off message).
* Pilot (if run) retuned and the final thresholds are saved in the script defaults **and** in each sidecar.
* Data received and `check_dataset.py` shows the acceptance table green (or a short list of gaps to fill).

## 8. Risks specific to Phase 1

| Risk | Mitigation |
|---|---|
| Slide detector tuned on 9 old 192 kHz examples fails on live 16 kHz audio | Pilot; thresholds in script constants + sidecars so a re-tune doesn't need re-recording the *taps* |
| Speech/TV triggers slide dumps | `rejected_long` counter, MAX_DUR, optional IMU gate, `speech_tv` stream to measure it |
| Hotkeys conflict with matplotlib defaults (`s`, `q`, `f`, …) | Use digits / function keys and rebind conflicting defaults at start-up |
| Wide windows overlap consecutive events | Dump per event (independent files); overlap is fine, the trainer de-duplicates by event time |
| Android uses chunk sizes ≠ 100 ms | Extractor already places chunks by timestamp; T5 covers odd boundaries |
