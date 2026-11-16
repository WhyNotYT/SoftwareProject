# Phase 1 — slide-capable recording server and data collection

Implementation of [`Plan_tapnet_v10_1.md`](../Plan_tapnet_v10_1.md) (part of [`Plan.md`](../Plan.md)).
Phase 2 (`Plan_tapnet_v10_2.md`) does not start until the data below exists.

**Status: code complete, tests T1–T7 pass, data collection is the only remaining step.**

---

## 1. What was delivered

| ID | File | Purpose |
|---|---|---|
| 1.1 | [`server_fft_microphone_stereo_slide.py`](../server_fft_microphone_stereo_slide.py) | Recording server: mic-led slide detector, wide tap windows, event-based slide capture, sidecars, modes + hotkeys, stream mode, `--headless` |
| — | [`slide_detector.py`](../slide_detector.py) | **Shared** detector: mic front-end, noise-floor tracker, slide state machine, FFT tap detector replay. Imported by the server *and* the tools (no re-implementation) |
| 1.2 | [`tools/calibrate_slide_detector.py`](calibrate_slide_detector.py) | Offline replay/tuning on the legacy examples and on the new dumps, threshold sweep, report file |
| 1.3 | [`tools/fake_phone.py`](fake_phone.py) | TCP client that streams a recorded CSV+WAV in the phone's protocol (192 kHz → 16 kHz), so the server is testable headless |
| 1.4 | [`tools/check_dataset.py`](check_dataset.py) | Audit of `Mark/recordings`: counts, sessions, phones, missing pairs, coverage, duration histograms, acceptance table |
| — | [`tools/test_phase1.py`](test_phase1.py) | T3–T7 tests (17 tests, no phone needed) |

The original `server_fft_microphone_stereo.py` is **untouched**: T7 asserts its original constants
and that it does not reference the new detector (`AI/Mark/` is not tracked by git, so a `git diff`
check would pass vacuously; only `MODE` is ever edited there, which is allowed).

## 2. The slide detector

```
every 10 ms, per channel c in {L,R}:
    e_c  = RMS of the 1.0–7.5 kHz band-pass (4th-order Butterworth, SOS, streaming)
    f_c  = 20th percentile of e_c over the last 5 s, excluding frames inside an event
    r    = max_c (e_c / f_c)

IDLE  -> ACTIVE  when r > R_HI = 3.0
ACTIVE-> ACTIVE  while r > R_LO = 2.5   (gaps < HANG are bridged)
ACTIVE-> END     when r <= R_LO for HANG = 120 ms
on END: 250 ms <= duration <= 2500 ms -> SLIDE, else rejected_short / rejected_long
then LOCKOUT 400 ms
```

Two guards were added after replaying real audio (both were real bugs, not tuning):

* **Warm-up gate.** Nothing can fire until the floor tracker holds ≥ 50 background frames (0.5 s).
  Without it, the first frames of every connection produced `r ≈ 1e10` (energy ÷ an unwarmed
  floor) and saved a bogus 1.3 s "slide" at stream start.
* **Floor hold + dead frames.** The floor is only recomputed when enough non-event frames exist,
  and frames at digital zero are ignored. Without it, a file that starts with digital silence
  froze the floor at 1e-9 forever, so one event never ended (and was rejected as *long*).

### Calibration result on the legacy examples (T1)

9 usable pairs, 192 kHz → 16 kHz, first 0.4 s cut, 10 ms frames:

| | result |
|---|---|
| slide found within ±0.5 s of marker 0 | **8/9** measurable files |
| the one miss | `tap_slide_2` — **the file the plan already flagged** ("no burst ≥ 0.27 s, don't force it") |
| slide found anywhere | 10/10 files |
| events per slide (fragments) | **exactly 1** (no fragmentation; the old detector produced 1–8 dumps) |
| rejected short / long | 23 / 0 |
| old FFT tap detector on the same files | 21 triggers over 9 files (median 1, range **1–8**) |

The extra events the tool lists are the **spoken countdown** in the 2018 clips (markers 2 and 1 at
0.9 s / 1.9 s) — i.e. speech, which is the known false-positive mode, not a detector fault. This is
why `stream_speech_tv` matters.

### Tap dumps must not trigger it (T2)

All **609** current dumps (left/right/up/down/front + `back_reject` + `move_reject`):

```
back_reject 0/32   down 0/95   front 0/104   left 0/101   move_reject 0/61   right 0/113   up 0/103
=> 0/609 (0.0 %)   false fires on tap dumps
```

Earlier — before the warm-up gate — 20/609 fired, all in the first 50 ms of the 0.4 s dump, which
is exactly the artefact the gate removes.

### Threshold sweep

`--sweep` ranks `R_HI × MIN_DUR × HANG`. The shipped values (`R_HI 3.0`, `MIN_DUR 250`, `HANG 120`)
are on the best plateau (9 near / 10 found / 0 fragments). `R_LO` was raised from the plan's 2.0 to
**2.5**: on these files it lifts the found rate from 7/9 to 8/9 without adding fragments. All
constants live in `SlideDetectorParams` and are written into every sidecar, so a re-tune never
requires re-recording the taps.

## 3. Server behaviour

| | old server | new server |
|---|---|---|
| Tap IMU window | −50…+50 ms | **−400…+200 ms** |
| Tap mic window | 0…+400 ms | **−400…+400 ms** |
| Slide dump | – | **onset−400 ms … end+300 ms** (one file per slide) |
| `HISTORY_SECONDS` | 1.0 (list rebuilt per sample) | **5.0** (`collections.deque`) |
| Sidecar | – | `motion_sensors/<mode>/NNNN.json` |
| Modes | one folder per run | 5 tap + 5 slide + `back_reject`/`move_reject` + 5 `stream_*`, switchable live |
| Headless | – | `--headless` |

**Hotkeys** (the live window must have focus):

| key | mode | key | mode |
|---|---|---|---|
| `1`..`5` | left, right, up, down, front | `i` | `stream_idle_hand` |
| `6`..`9`,`0` | slide_left, slide_right, slide_up, slide_down, slide_front | `w` | `stream_walking` |
| `b`, `c` | back_reject, move_reject (extra modes) | `t` | `stream_speech_tv` |
| `q` | quit | `o` / `n` | `stream_wear_on_off` / `stream_table_noise` |

`--extra-modes naming` adds more class folders (recorded with the FFT tap trigger + wide windows,
class `reject`, which Phase 2 maps to `none`).

**Sidecar fields** (plan §2.3): `schema_version, session, phone, operator, mode, class, trigger,
t_detect_ns, t_onset_ns, t_end_ns, imu_window_ns, mic_window_ns, mic_coverage, imu_rate_hz,
detector_params, floors{L,R}, imu_corroboration{accel_hp_ratio,gyro_ratio,baseline_ns}, slide_event
{r_peak, r_mean, duration_s, candidate_ns, truncated}, notes`.

Verified on a real legacy slide streamed through the server: onset correct, duration 460 ms,
**mic coverage 100 %**, `floors L 0.717 / R 1.883` (the measured 1.6–2.4× L/R mismatch),
`r_peak 94`, `accel_hp_ratio 18.2`.

**Stream mode layout.** Chunks use the same paired layout as every other mode —
`motion_sensors/stream_<scene>/NNNN.csv` + `mic/stream_<scene>/NNNN.wav` + sidecar — rather than
the `recordings/stream/<scene>/NNNN.{csv,wav}` sketch in the plan, so the Phase-2 loader has one
code path for all modes. A chunk is written when both streams cover a whole `--stream-chunk-seconds`
(default 60 s); the incomplete tail is dropped on exit (switch mode instead of quitting to keep it).

## 4. Test results (no phone)

```
cd AI
MPLBACKEND=Agg .venv/bin/python Mark/tools/test_phase1.py -v
```

| Test | Criterion | Result |
|---|---|---|
| T1 calibration replay | ≥ 8/10 found near marker 0, 1 event per slide | **8/9 measurable** (miss = `tap_slide_2`, flagged in the plan), **0 fragments** |
| T2 tap WAVs | 0 slide events | **0/609** |
| T3 fake_phone → server, slide | 1 dump, coverage ≥ 99 %, spans onset−400 … end+300, sidecar filled | **pass** |
| T4 fake_phone → server, tap | IMU −400…+200 ms, mic −400…+400 ms | **pass** |
| T5 extractor unit tests | zero-fill gaps, overlap, boundary inside window | **6 tests pass** |
| T6 `REMOVE_LAST` | CSV + WAV + sidecar together, IDs consistent | **pass** |
| T7 original server | keeps its constants, no reference to the new detector | **pass** |
| stream mode | 1 s chunk written, class `stream`, coverage 100 %, no tap/slide dump | **pass** |

Extra tests (20 in total): `AudioFrameAssembler` with odd chunk sizes, detector on synthetic
silence / click / long noise / one burst, stream mode, and the plotting code paths (Agg).

## 5. Known limitations

1. **Speech looks like a slide.** A 0.3–2.5 s loud 1–7.5 kHz passage (talking, TV) satisfies the
   duration rule. The legacy clips show exactly that (the countdown). Mitigations: `rejected_long`
   for > 2.5 s, the `stream_speech_tv` stream to measure it, and the recorded (not enforced) IMU
   corroboration. **Do not talk during slide sessions.**
2. **A dump shorter than 0.5 s cannot be replayed in isolation** — the floor tracker has no history,
   so the replay starts in WARMUP. The live stream is continuous, so this only affects offline
   replay of the old 0.4 s dumps.
3. **IMU ↔ mic timing is still unverified** (Phase 2, step P2.1) — the fake phone assumes the WAV
   starts with the CSV's `audio_start` row.
4. Tuning input is 9 legacy pairs from 2018 at 192 kHz. The real tuning input is the pilot.

## 6. Hand-off: data collection

Record with `server_fft_microphone_stereo_slide.py`, then send `Mark/recordings/` (zip).

```bash
cd AI
.venv/bin/python Mark/server_fft_microphone_stereo_slide.py --session s1 --phone <phone-name>
```

Set `--session` to a **new string for every session** (different day/room) and `--phone` to the
device name: the trainer splits and stratifies by them, and the whole point of ≥ 3 sessions per class
is a session-held-out test.

| Data | Min | Target | Notes |
|---|---|---|---|
| `left, right, up, down, front` taps | 100 each | 150 each | main phone |
| `slide_*` | 100 | 150 (≥ 25 per side) | both directions, mixed speeds |
| second phone, same classes | 30 each | 50 each | cross-device test |
| `stream_*` negatives | 8 min | 15 min total | idle_hand, walking, speech_tv, wear_on_off, table_noise |
| `back_reject` / `move_reject` | keep collecting | — | your negative classes, Phase 2 maps them to `none` |

Current state (`check_dataset.py`, 609 dumps): left 101, right 113, up 103, down 95, front 104,
`back_reject` 32, `move_reject` 61 — **slide 0, streams 0, one session, one phone**.

Variation matters more than count: light/medium/hard, index vs thumb, position along the side,
headset on the face vs held in hand; for slides — direction, speed, pressure, fingertip vs nail,
one vs two fingers, start/stop points. Pace ~1 event per 1.5–2 s and use the app's remove-last for
mislabelled events.

After the pilot (20 slides + 10 taps per class + 2 min `stream_idle_hand`) run:

```bash
.venv/bin/python Mark/tools/check_dataset.py Mark/recordings
.venv/bin/python Mark/tools/calibrate_slide_detector.py --recordings Mark/recordings
```

and send me the output; I will retune the thresholds before the bulk recording if needed.

## 7. Note on the live session

While testing, `fake_phone.py` was briefly pointed at the server on port 5000 **while a recording
session was running**. No dump was created from it (no file in `recordings/` carries the 2018
timestamps, and no file was written in that time window), but from now on `fake_phone.py` defaults
to port **5099** so a test cannot hit the live server by accident. Pass `--port 5000` explicitly if
you ever want that.
