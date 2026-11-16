"""Stereo recording server with a microphone-led slide detector (TapNet v10, Phase 1).

This is a copy of `server_fft_microphone_stereo.py` with the Phase-1 changes from
`Plan_tapnet_v10_1.md` §2.  The original file is not modified; it still records taps with the
narrow windows.

What changed
------------
* **Slide detection** runs in the slide modes (`slide_left` … `slide_front`) and is microphone-led:
  1.0–7.5 kHz band energy every 10 ms, per-channel noise floor, `r = max_c(e_c/f_c)`, and a
  duration-based state machine (see `slide_detector.py`, imported — not re-implemented here).
  The FFT tap detector runs only in the tap modes, so a slide is never split by a tap trigger.
* **Wider windows.** Tap: IMU −400…+200 ms, mic −400…+400 ms (v10 needs 0.32 s ending up to
  +100 ms after the impact, with room to replay other triggers). Slide: IMU *and* mic from
  onset − 400 ms to end + 300 ms, one file per slide.
* **Event-based capture.** A slide is only written once it has ended, so the file contains the
  whole slide instead of one 0.4 s slice.
* **`HISTORY_SECONDS` 1.0 → 5.0**, stored in `collections.deque` (the original rebuilt a list on
  every sample, which is O(n) and would be ~5× slower at 5 s).
* **Sidecar** `motion_sensors/<mode>/NNNN.json` written atomically with the CSV/WAV pair:
  session, phone, class, trigger, onset/end/detect times, both windows, mic coverage, IMU rate,
  detector parameters, per-channel mic floors, IMU corroboration and the slide's own statistics.
* **Modes** for the class folders (taps, slides, and `stream_<scene>` negatives), switchable with
  **hotkeys** while the server runs; the noise-floor tracker runs in every mode so the floors in
  the sidecars always reflect the current room.
* **Stream mode** (`stream_<scene>`): no triggers, continuous 60 s chunks of IMU + mic, used as
  negative data and to measure false fires per minute.
* **`--headless`** (matplotlib `Agg`, no window) so `fake_phone.py` can drive it in a test.
* Live view keeps the FFT panels and adds the mic ratio `r` trace with the `R_HI`/`R_LO` lines and
  the detector state, plus a periodic counter line.

Protocol, responses (`TAP_DETECTED`, `SAMPLE_SAVED`, `SAVE_FAILED`, `TAP_REMOVED`, …), folder
layout and file naming are unchanged, so the Android app needs no update.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import csv
import json
import math
import os
import queue
import re
import signal
import socket
import sys
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from slide_detector import (          # noqa: E402  (path bootstrap must come first)
    FftTapDetector,
    FftTapParams,
    MIC_BYTES_PER_FRAME,
    MIC_CHANNELS,
    MIC_SAMPLE_RATE_HZ,
    MIC_SAMPLE_WIDTH_BYTES,
    SlideDetector,
    SlideDetectorParams,
    compute_fft_spectrum,
    fft_tap_areas,
    integrate_area,
    pcm16_to_array,
)


# =============================================================================
# Command line
# =============================================================================


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Slide-capable stereo recording server")
    parser.add_argument("--headless", action="store_true",
                        help="no window (matplotlib Agg); for fake_phone.py tests")
    parser.add_argument("--host", default=None, help=f"bind address (default {0})".format("0.0.0.0"))
    parser.add_argument("--port", type=int, default=None, help="TCP port (default 5000)")
    parser.add_argument("--plots", default=None, help="plot folder name (default: fft)")
    parser.add_argument("--mode", default=None,
                        help="initial mode: left/right/up/down/front, slide_<side>, stream_<scene>")
    parser.add_argument("--session", default=None, help="SESSION string stored in every sidecar")
    parser.add_argument("--phone", default=None, help="PHONE string stored in every sidecar")
    parser.add_argument("--operator", default=None, help="operator name (optional)")
    parser.add_argument("--recordings-dir", default=None, help="override the recordings folder")
    parser.add_argument("--no-plot-metrics", action="store_true", help="hide the FFT metrics panel")
    parser.add_argument("--exit-after-saves", type=int, default=0,
                        help="exit after N saved recordings (0 = run until closed)")
    parser.add_argument("--stream-chunk-seconds", type=float, default=60.0)
    parser.add_argument("--r-hi", type=float, default=SlideDetectorParams.r_hi)
    parser.add_argument("--r-lo", type=float, default=SlideDetectorParams.r_lo)
    parser.add_argument("--min-dur-ms", type=float, default=SlideDetectorParams.min_dur_ms)
    parser.add_argument("--hang-ms", type=float, default=SlideDetectorParams.hang_ms)
    parser.add_argument("--max-dur-ms", type=float, default=SlideDetectorParams.max_dur_ms)
    parser.add_argument("--lockout-ms", type=float, default=SlideDetectorParams.lockout_ms)
    parser.add_argument("--extra-modes", default="back_reject,move_reject",
                        help="comma-separated extra class folders recorded with the FFT tap trigger "
                             "and the wide windows (default: back_reject; Phase 2 maps them to none)")
    parser.add_argument("--quiet", action="store_true", help="only print saves and errors")
    args, _unknown = parser.parse_known_args(argv)
    return args


ARGS = parse_args()
HEADLESS = bool(ARGS.headless) or os.environ.get("MPLBACKEND", "").lower() == "agg"

import matplotlib                        # noqa: E402
matplotlib.use("Agg" if HEADLESS else "TkAgg")
import matplotlib.pyplot as plt          # noqa: E402


# =============================================================================
# Configuration
# =============================================================================

# Network
HOST = ARGS.host or "0.0.0.0"
PORT = ARGS.port if ARGS.port is not None else 5000

# Who / where (stored in every sidecar; the trainer splits and stratifies by them)
SESSION = ARGS.session or "session1"
PHONE = ARGS.phone or "phone1"
OPERATOR = ARGS.operator or ""

# Tap detection (the original FFT-area detector)
DETECTION_SENSOR = "accel"          # "accel" or "gyro"
COOLDOWN_SAMPLES = 10               # derivative modes only (not used by the FFT trigger)
THRESHOLD = 20                      # derivative mode threshold (m/s^3), not used by the FFT trigger

# Tap windows (v10: wider than the original -50..+50 / 0..+400)
TAP_IMU_BEFORE_MS = 400
TAP_IMU_AFTER_MS = 200
TAP_MIC_BEFORE_MS = 400
TAP_MIC_AFTER_MS = 400

# Slide windows (relative to the detector's onset / end)
SLIDE_PRE_MS = 400
SLIDE_POST_MS = 300

# History
HISTORY_SECONDS = 5.0               # must exceed the longest capture window
RECORDINGS_DIR = Path(ARGS.recordings_dir).resolve() if ARGS.recordings_dir \
    else Path(__file__).resolve().parent / "recordings"
MOTION_RECORDING_FOLDER = "motion_sensors"
MIC_RECORDING_FOLDER = "mic"
SIDECAR_SCHEMA_VERSION = 1

# Live plot
PLOT_TYPE = ARGS.plots or "fft"
PLOT_WINDOW_SECONDS = 10
PLOT_Y_LIMIT = 2000
FFT_WINDOW_SECONDS = 0.1
FFT_MAX_FREQUENCY_HZ = 200
FFT_Y_LIMIT = 1
FFT_MIN_SAMPLES = 8
# Do not run the tap trigger until the FFT buffer really spans the analysis window: with only a few
# samples the integrated area is meaningless and the trigger fires on the very first samples of a
# connection (a bogus dump at the start of every session).
FFT_WARMUP_SECONDS = 0.08
FFT_AREA_START_HZ = 50
FFT_TAP_AREA_SUM_THRESHOLD = 15.0
FFT_TAP_AREA_RATIO_THRESHOLD = 15.0
PLOT_FFT_METRICS_OVER_TIME = not ARGS.no_plot_metrics
MIC_TRACE_SECONDS = 12.0
PLOT_REFRESH_SECONDS = 0.05
PLOT_SIZE = (10, 9)
COUNTER_INTERVAL_SECONDS = 5.0

# Microphone stream
MIC_CHUNK_DURATION_MS = 100         # only used to document the phone's cadence

FFT_PARAMS = FftTapParams(
    window_seconds=FFT_WINDOW_SECONDS,
    max_frequency_hz=FFT_MAX_FREQUENCY_HZ,
    min_samples=FFT_MIN_SAMPLES,
    area_start_hz=FFT_AREA_START_HZ,
    area_sum_threshold=FFT_TAP_AREA_SUM_THRESHOLD,
    area_ratio_threshold_percent=FFT_TAP_AREA_RATIO_THRESHOLD,
)

SLIDE_PARAMS = SlideDetectorParams(
    r_hi=ARGS.r_hi,
    r_lo=ARGS.r_lo,
    hang_ms=ARGS.hang_ms,
    min_dur_ms=ARGS.min_dur_ms,
    max_dur_ms=ARGS.max_dur_ms,
    lockout_ms=ARGS.lockout_ms,
)

# Modes
EXTRA_MODES = tuple(name.strip() for name in (ARGS.extra_modes or "").split(",") if name.strip())
TAP_MODES = ("left", "right", "up", "down", "front")
SLIDE_MODES = ("slide_left", "slide_right", "slide_up", "slide_down", "slide_front")
STREAM_SCENES = ("idle_hand", "walking", "speech_tv", "wear_on_off", "table_noise")
MODE_ALIASES = {"top": "up", "bottom": "down"}
HOTKEY_MODES = {str(index + 1): name for index, name in enumerate(TAP_MODES)}
HOTKEY_MODES.update(dict(zip(("6", "7", "8", "9", "0"), SLIDE_MODES)))
HOTKEY_EXTRA = dict(zip("bcghkmprsvxyz", EXTRA_MODES))
HOTKEY_STREAMS = {"i": "idle_hand", "w": "walking", "t": "speech_tv",
                  "o": "wear_on_off", "n": "table_noise"}

# Sensor names accepted from Android
SENSORS = {"accel", "gyro", "mag"}

# Saved/skipped counters (main thread only)
COUNTERS = dict(saved_tap=0, saved_slide=0, saved_stream=0, rejected_short=0,
                rejected_long=0, save_failed=0)


# =============================================================================
# Mode helpers
# =============================================================================


def normalise_mode(mode):
    mode = MODE_ALIASES.get(mode, mode)
    if mode in TAP_MODES or mode in SLIDE_MODES or mode in EXTRA_MODES:
        return mode
    if mode.startswith("stream_") and mode[len("stream_"):] in STREAM_SCENES:
        return mode
    raise ValueError(f"unknown mode '{mode}'")


def mode_class(mode):
    """Training class of a mode (aliases already resolved)."""
    if mode in TAP_MODES:
        return mode
    if mode in EXTRA_MODES:
        return "reject"
    if mode in SLIDE_MODES:
        return "slide"
    if mode.startswith("stream_"):
        return "stream"
    return "unknown"


def mode_trigger(mode):
    if mode in TAP_MODES or mode in EXTRA_MODES:
        return "tap_fft"
    if mode in SLIDE_MODES:
        return "slide_audio"
    if mode.startswith("stream_"):
        return "stream"
    return "unknown"


def is_tap_mode(mode):
    """Any mode that records event dumps with the FFT tap trigger (taps + reject classes)."""
    return mode in TAP_MODES or mode in EXTRA_MODES


def is_slide_mode(mode):
    return mode in SLIDE_MODES


def is_stream_mode(mode):
    return mode.startswith("stream_")


# =============================================================================
# Network input and Android protocol
# =============================================================================


def send_response(conn, message):
    """Send one newline-terminated response to Android (ignored when no client is attached)."""
    if conn is None:
        return
    try:
        conn.sendall((message + "\n").encode("utf-8"))
    except OSError:
        # The phone may have disconnected while a capture was being saved.
        pass


def queue_client_message(row, conn, events):
    """Parse commands, microphone chunks, and ordinary sensor CSV rows."""
    if row in (["CMD", "REMOVE_LAST"], ["REMOVE_LAST"]):
        events.put(("remove_last", conn))
        return

    # MIC,<chunk_start_ns>,<sample_rate>,<base64 interleaved PCM16 stereo bytes>
    if row and row[0] == "MIC":
        if len(row) != 4:
            return
        try:
            timestamp_ns = int(row[1])
            sample_rate = int(row[2])
            pcm_data = base64.b64decode(row[3], validate=True)
        except (ValueError, binascii.Error):
            return
        if sample_rate != MIC_SAMPLE_RATE_HZ or not pcm_data:
            return
        if len(pcm_data) % MIC_BYTES_PER_FRAME != 0:
            return
        events.put(("mic", conn, (timestamp_ns, sample_rate, pcm_data)))
        return

    if len(row) != 5 or row[0] == "t_ns" or row[1] not in SENSORS:
        return

    try:
        timestamp_ns = int(row[0])
        x, y, z = map(float, row[2:5])
    except ValueError:
        return

    events.put(("sample", conn, (timestamp_ns, row[1], x, y, z)))


def read_client(conn, address, events):
    """Read CSV rows and commands from one connected Android client."""
    print(f"Connected: {address}")
    try:
        with conn.makefile("r", encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                queue_client_message(row, conn, events)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        print(f"Connection read error: {error}")
    print(f"Disconnected: {address}")


def receive_connections(events):
    """Accept clients. Sensor processing stays in the main thread."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, PORT))
        server.listen()
        print(f"Listening on {HOST}:{PORT}...")
        while True:
            conn, address = server.accept()
            with conn:
                read_client(conn, address, events)


# =============================================================================
# Recording storage
# =============================================================================


def _safe_folder_name(value, setting_name):
    safe_value = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    if not safe_value:
        raise ValueError(f"{setting_name} must contain at least one letter or number")
    return safe_value


def recording_directories(plot_type, mode):
    """Return the paired motion-sensor CSV, microphone WAV and sidecar directories."""
    safe_plot_type = _safe_folder_name(plot_type, "PLOT_TYPE")
    safe_mode = _safe_folder_name(mode, "MODE")
    plot_directory = RECORDINGS_DIR / safe_plot_type
    motion_directory = plot_directory / MOTION_RECORDING_FOLDER / safe_mode
    mic_directory = plot_directory / MIC_RECORDING_FOLDER / safe_mode
    return motion_directory, mic_directory


def existing_recording_indices(plot_type, mode):
    """Return numeric IDs found on either side (CSV / WAV / sidecar) of the pair."""
    motion_directory, mic_directory = recording_directories(plot_type, mode)
    indices = set()
    for directory, suffixes in ((motion_directory, (".csv", ".json")), (mic_directory, (".wav",))):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.suffix in suffixes and path.stem.isdigit():
                indices.add(int(path.stem))
    return indices


def next_recording_index(plot_type, mode):
    """Choose one shared four-digit ID for the CSV, WAV and sidecar."""
    return max(existing_recording_indices(plot_type, mode), default=0) + 1


def save_recording_pair(plot_type, mode, samples, mic_pcm, sidecar=None):
    """Save one synchronized motion CSV, microphone WAV and optional JSON sidecar.

    All three files are written to temporary names and published with os.replace only after every
    one of them succeeded, so a crash or a full disk never leaves a half pair behind.
    """
    if not samples:
        raise ValueError("No motion-sensor samples found in the capture window")
    if not mic_pcm:
        raise ValueError("No microphone data found in the microphone window")
    if len(mic_pcm) % MIC_BYTES_PER_FRAME != 0:
        raise ValueError("Microphone PCM data has an incomplete stereo frame")

    motion_directory, mic_directory = recording_directories(plot_type, mode)
    motion_directory.mkdir(parents=True, exist_ok=True)
    mic_directory.mkdir(parents=True, exist_ok=True)

    recording_id = next_recording_index(plot_type, mode)
    filename = f"{recording_id:04d}"
    csv_path = motion_directory / f"{filename}.csv"
    json_path = motion_directory / f"{filename}.json" if sidecar is not None else None
    wav_path = mic_directory / f"{filename}.wav"
    csv_temp = motion_directory / f".{filename}.csv.tmp"
    json_temp = motion_directory / f".{filename}.json.tmp"
    wav_temp = mic_directory / f".{filename}.wav.tmp"

    ordered_samples = sorted(samples, key=lambda sample: sample[0])
    try:
        with csv_temp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["t_ns", "sensor", "x", "y", "z"])
            writer.writerows(ordered_samples)
        if json_path is not None:
            with json_temp.open("w", encoding="utf-8") as file:
                json.dump(sidecar, file, indent=1, sort_keys=True)
        with wave.open(str(wav_temp), "wb") as wav_file:
            wav_file.setnchannels(MIC_CHANNELS)
            wav_file.setsampwidth(MIC_SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(MIC_SAMPLE_RATE_HZ)
            wav_file.writeframes(mic_pcm)
        os.replace(csv_temp, csv_path)
        if json_path is not None:
            os.replace(json_temp, json_path)
        os.replace(wav_temp, wav_path)
    except Exception:
        for path in (csv_temp, json_temp, wav_temp, csv_path, json_path, wav_path):
            if path is None:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    return recording_id, csv_path, wav_path, json_path


def remove_last_recording_pair(plot_type, mode):
    """Delete the largest-numbered CSV, WAV and sidecar together."""
    indices = existing_recording_indices(plot_type, mode)
    if not indices:
        return None

    recording_id = max(indices)
    motion_directory, mic_directory = recording_directories(plot_type, mode)
    filename = f"{recording_id:04d}"
    paths = (
        motion_directory / f"{filename}.csv",
        motion_directory / f"{filename}.json",
        mic_directory / f"{filename}.wav",
    )
    removed_paths = []
    for path in paths:
        if path.exists():
            path.unlink()
            removed_paths.append(path)
    return recording_id, removed_paths


def handle_remove_command(conn, mode):
    """Remove the latest paired recording (incl. sidecar) and acknowledge the result."""
    try:
        removed = remove_last_recording_pair(PLOT_TYPE, mode)
    except (OSError, ValueError) as error:
        print(f"Could not remove recording pair: {error}")
        send_response(conn, "REMOVE_FAILED")
        return

    if removed is None:
        print(f"No recordings to remove in mode '{mode}'")
        send_response(conn, "NO_SAMPLE_TO_REMOVE")
    else:
        recording_id, paths = removed
        print(f"Removed recording {recording_id:04d}: {paths}")
        send_response(conn, "TAP_REMOVED")


# =============================================================================
# Microphone window extraction
# =============================================================================


def extract_microphone_window(chunks, start_ns, end_ns,
                              sample_rate=MIC_SAMPLE_RATE_HZ, channels=MIC_CHANNELS):
    """Place chunk samples on a fixed 16 kHz timeline for the requested window.

    Missing positions stay zero (and are reported through the coverage), chunks may overlap or
    start/end outside the window, and chunk boundaries may fall anywhere inside it.
    Returns (pcm_bytes, coverage_fraction).
    """
    bytes_per_frame = channels * MIC_SAMPLE_WIDTH_BYTES
    frame_count = int(round((end_ns - start_ns) * sample_rate / 1_000_000_000))
    if frame_count <= 0:
        return b"", 0.0

    output = np.zeros((frame_count, channels), dtype=np.int16)
    covered = np.zeros(frame_count, dtype=bool)

    for chunk in sorted(chunks, key=lambda item: item["start_ns"]):
        if chunk["sample_rate"] != sample_rate:
            continue
        pcm = chunk["pcm"]
        frames = len(pcm) // bytes_per_frame
        if frames <= 0:
            continue
        block = np.frombuffer(pcm[:frames * bytes_per_frame], dtype="<i2").reshape(frames, channels)

        target_start = int(round((chunk["start_ns"] - start_ns) * sample_rate / 1_000_000_000))
        source_start = max(0, -target_start)
        destination_start = max(0, target_start)
        copy_frames = min(frames - source_start, frame_count - destination_start)
        if copy_frames <= 0:
            continue

        output[destination_start:destination_start + copy_frames] = block[source_start:source_start + copy_frames]
        covered[destination_start:destination_start + copy_frames] = True

    coverage = float(covered.mean()) if frame_count else 0.0
    return output.tobytes(), coverage


def mic_window_pcm(chunks, start_ns, end_ns):
    return extract_microphone_window(chunks, start_ns, end_ns)


# =============================================================================
# IMU corroboration (recorded, never enforced)
# =============================================================================


def imu_corroboration(samples, event_start_ns, event_end_ns):
    """High-pass (first-difference) accel and gyro RMS ratio: event / quiet baseline.

    The IMU barely sees a slide (Plan.md §1), so this is stored as evidence in the sidecar and is
    only enforced if the pilot shows speech/ambient false dumps.
    """
    result = {"accel_hp_ratio": None, "gyro_ratio": None, "baseline_ns": None}
    for sensor, key in (("accel", "accel_hp_ratio"), ("gyro", "gyro_ratio")):
        rows = [(t, (x, y, z)) for t, s, x, y, z in samples if s == sensor]
        rows.sort(key=lambda item: item[0])
        if len(rows) < 8:
            continue

        times = np.asarray([row[0] for row in rows], dtype=np.float64)
        values = np.asarray([row[1] for row in rows], dtype=np.float64)
        dt = np.diff(times) / 1e9
        valid = dt > 0
        if valid.sum() < 4:
            continue
        derivative = np.diff(values, axis=0)[valid] / dt[valid][:, None]
        derivative_t = times[1:][valid]

        in_event = (derivative_t >= event_start_ns) & (derivative_t <= event_end_ns)
        baseline = (derivative_t >= event_start_ns - 400_000_000) & (derivative_t <= event_start_ns - 50_000_000)
        if baseline.sum() < 4:
            baseline = (derivative_t >= times[0]) & (derivative_t < event_start_ns)
        if in_event.sum() < 3 or baseline.sum() < 3:
            continue

        event_rms = float(np.sqrt(np.mean(derivative[in_event] ** 2)))
        baseline_rms = float(np.sqrt(np.mean(derivative[baseline] ** 2))) + 1e-12
        result[key] = event_rms / baseline_rms
        result["baseline_ns"] = int(derivative_t[baseline][0])
    return result


def imu_rate_hz(samples):
    times = sorted(t for t, sensor, *_ in samples if sensor == "accel")
    if len(times) < 3:
        return None
    intervals = np.diff(np.asarray(times, dtype=np.float64)) / 1e9
    intervals = intervals[intervals > 0]
    if len(intervals) == 0:
        return None
    return float(1.0 / np.median(intervals))


# =============================================================================
# Sidecar
# =============================================================================


def build_sidecar(mode, trigger, imu_window, mic_window, mic_coverage,
                  t_detect_ns, samples, slide_event=None, notes=""):
    """Metadata stored next to each CSV/WAV pair (plan §2.3)."""
    class_name = mode_class(mode)
    sidecar = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "session": SESSION,
        "phone": PHONE,
        "operator": OPERATOR,
        "mode": mode,
        "class": class_name,
        "trigger": trigger,
        "t_detect_ns": int(t_detect_ns),
        "t_onset_ns": int(slide_event.onset_ns) if slide_event is not None else None,
        "t_end_ns": int(slide_event.end_ns) if slide_event is not None else None,
        "imu_window_ns": [int(imu_window[0]), int(imu_window[1])],
        "mic_window_ns": [int(mic_window[0]), int(mic_window[1])],
        "mic_coverage": round(float(mic_coverage), 6),
        "imu_rate_hz": imu_rate_hz(samples),
        "detector_params": {},
        "floors": None,
        "imu_corroboration": {},
        "notes": notes,
    }

    if trigger == "slide_audio":
        sidecar["detector_params"] = SLIDE_PARAMS.to_sidecar()
        if slide_event is not None:
            sidecar["floors"] = {"L": slide_event.floor_l, "R": slide_event.floor_r}
            sidecar["slide_event"] = {
                "r_peak": slide_event.r_peak,
                "r_mean": slide_event.r_mean,
                "duration_s": slide_event.duration_s,
                "candidate_ns": (int(slide_event.candidate_ns)
                                 if slide_event.candidate_ns is not None else None),
                "truncated": bool(slide_event.truncated),
            }
    else:
        sidecar["detector_params"] = FFT_PARAMS.to_sidecar()
        sidecar["floors"] = {"L": CURRENT_FLOORS.get("L"), "R": CURRENT_FLOORS.get("R")}

    if slide_event is not None or class_name == "slide":
        event_start = slide_event.onset_ns if slide_event is not None else imu_window[0]
        event_end = slide_event.end_ns if slide_event is not None else imu_window[1]
        sidecar["imu_corroboration"] = imu_corroboration(samples, event_start, event_end)

    return sidecar


# Current mic noise floors, updated by the main loop so every sidecar records the room.
CURRENT_FLOORS = {"L": None, "R": None}


# =============================================================================
# Capture window management
# =============================================================================


class CaptureManager:
    """Buffer synchronized motion and audio streams and save event-centered pairs."""

    def __init__(self, plot_type=PLOT_TYPE):
        self.plot_type = plot_type
        self.history = deque()
        self.mic_history = deque()
        self.pending = []
        self.latest_timestamp_ns = None
        self.latest_mic_end_ns = None
        self.history_ns = int(HISTORY_SECONDS * 1_000_000_000)

        longest_capture_ns = max(
            int(TAP_IMU_BEFORE_MS * 1e6) + int(TAP_IMU_AFTER_MS * 1e6),
            int(TAP_MIC_BEFORE_MS * 1e6) + int(TAP_MIC_AFTER_MS * 1e6),
            int(SLIDE_PRE_MS * 1e6) + int(SLIDE_POST_MS * 1e6) + int(SLIDE_PARAMS.max_dur_ms * 1e6),
        )
        if self.history_ns <= longest_capture_ns:
            raise ValueError("HISTORY_SECONDS must exceed the longest configured capture window")

    # -- ingestion
    def add_sample(self, sample):
        """Add one IMU/motion-sensor row and maintain its rolling history."""
        self.history.append(sample)
        timestamp_ns = sample[0]
        if self.latest_timestamp_ns is None or timestamp_ns > self.latest_timestamp_ns:
            self.latest_timestamp_ns = timestamp_ns
        cutoff_ns = self.latest_timestamp_ns - self.history_ns
        while self.history and self.history[0][0] < cutoff_ns:
            self.history.popleft()
        self.save_ready_captures()

    def add_mic_chunk(self, timestamp_ns, sample_rate, pcm_data):
        """Add a microphone chunk with its timestamp for the first audio frame."""
        if sample_rate != MIC_SAMPLE_RATE_HZ:
            return
        if not pcm_data or len(pcm_data) % MIC_BYTES_PER_FRAME != 0:
            return

        frame_count = len(pcm_data) // MIC_BYTES_PER_FRAME
        duration_ns = round(frame_count * 1_000_000_000 / sample_rate)
        chunk_end_ns = timestamp_ns + duration_ns

        self.mic_history.append({
            "start_ns": timestamp_ns,
            "end_ns": chunk_end_ns,
            "sample_rate": sample_rate,
            "pcm": pcm_data,
        })
        if self.latest_mic_end_ns is None or chunk_end_ns > self.latest_mic_end_ns:
            self.latest_mic_end_ns = chunk_end_ns
        cutoff_ns = self.latest_mic_end_ns - self.history_ns
        while self.mic_history and self.mic_history[0]["end_ns"] < cutoff_ns:
            self.mic_history.popleft()
        self.save_ready_captures()

    # -- scheduling
    def start_tap_capture(self, timestamp_ns, conn, mode):
        """Schedule IMU -400..+200 ms and microphone -400..+400 ms around the trigger."""
        imu_start = timestamp_ns - int(TAP_IMU_BEFORE_MS * 1e6)
        imu_end = timestamp_ns + int(TAP_IMU_AFTER_MS * 1e6)
        mic_start = timestamp_ns - int(TAP_MIC_BEFORE_MS * 1e6)
        mic_end = timestamp_ns + int(TAP_MIC_AFTER_MS * 1e6)
        self.pending.append({
            "kind": "tap",
            "plot_type": self.plot_type,
            "mode": mode,
            "trigger": "tap_fft",
            "t_detect_ns": timestamp_ns,
            "imu_start_ns": imu_start,
            "imu_end_ns": imu_end,
            "mic_start_ns": mic_start,
            "mic_end_ns": mic_end,
            "slide_event": None,
            "conn": conn,
        })
        send_response(conn, "TAP_DETECTED")
        print(f"Tap detected at {timestamp_ns}; IMU -{TAP_IMU_BEFORE_MS}..+{TAP_IMU_AFTER_MS} ms, "
              f"mic -{TAP_MIC_BEFORE_MS}..+{TAP_MIC_AFTER_MS} ms; mode={mode}, plot={self.plot_type}")
        self.save_ready_captures()

    def start_slide_capture(self, event, conn, mode):
        """Schedule IMU and microphone from onset -400 ms to end +300 ms of one slide."""
        imu_start = event.onset_ns - int(SLIDE_PRE_MS * 1e6)
        imu_end = event.end_ns + int(SLIDE_POST_MS * 1e6)
        self.pending.append({
            "kind": "slide",
            "plot_type": self.plot_type,
            "mode": mode,
            "trigger": "slide_audio",
            "t_detect_ns": event.end_ns,
            "imu_start_ns": imu_start,
            "imu_end_ns": imu_end,
            "mic_start_ns": imu_start,
            "mic_end_ns": imu_end,
            "slide_event": event,
            "conn": conn,
        })
        send_response(conn, "TAP_DETECTED")
        print(f"Slide detected: onset {event.onset_ns}, end {event.end_ns}, "
              f"duration {event.duration_s * 1000:.0f} ms, r_peak {event.r_peak:.1f}; "
              f"IMU+mic {SLIDE_PRE_MS} ms before .. {SLIDE_POST_MS} ms after; mode={mode}")
        self.save_ready_captures()

    # -- saving
    def save_ready_captures(self):
        """Save captures only after both streams have reached their end times."""
        if not self.pending:
            return
        if self.latest_timestamp_ns is None or self.latest_mic_end_ns is None:
            return

        waiting = []
        for capture in self.pending:
            imu_ready = self.latest_timestamp_ns >= capture["imu_end_ns"]
            mic_ready = self.latest_mic_end_ns >= capture["mic_end_ns"]
            if not (imu_ready and mic_ready):
                waiting.append(capture)
                continue

            motion_rows = [row for row in self.history
                           if capture["imu_start_ns"] <= row[0] <= capture["imu_end_ns"]]
            mic_pcm, mic_coverage = extract_microphone_window(
                self.mic_history, capture["mic_start_ns"], capture["mic_end_ns"])

            notes = ""
            if mic_coverage < 0.99:
                notes = f"microphone coverage {mic_coverage * 100:.1f}% (zero-filled gaps)"
            sidecar = build_sidecar(
                capture["mode"], capture["trigger"],
                (capture["imu_start_ns"], capture["imu_end_ns"]),
                (capture["mic_start_ns"], capture["mic_end_ns"]),
                mic_coverage, capture["t_detect_ns"], motion_rows,
                slide_event=capture["slide_event"], notes=notes)

            try:
                recording_id, csv_path, wav_path, json_path = save_recording_pair(
                    capture["plot_type"], capture["mode"], motion_rows, mic_pcm, sidecar)
            except (OSError, ValueError, wave.Error) as error:
                print(f"Could not save recording pair: {error}")
                COUNTERS["save_failed"] += 1
                send_response(capture["conn"], "SAVE_FAILED")
                continue

            COUNTERS["saved_slide" if capture["kind"] == "slide" else "saved_tap"] += 1
            span = (capture["mic_end_ns"] - capture["mic_start_ns"]) / 1e6
            print(f"Saved {'slide' if capture['kind'] == 'slide' else 'tap'} {recording_id:04d}: "
                  f"{len(motion_rows)} motion rows ({span:.0f} ms window) -> {csv_path}; "
                  f"audio coverage={mic_coverage * 100:.1f}% -> {wav_path}")
            if mic_coverage < 0.99:
                print(f"WARNING: microphone recording {recording_id:04d} contains zero-filled "
                      f"gaps ({(1.0 - mic_coverage) * 100:.1f}%)")
            send_response(capture["conn"], "SAMPLE_SAVED")

        self.pending = waiting


class StreamWriter:
    """Continuous 60 s IMU + mic chunks for the `stream_<scene>` modes (negative data)."""

    def __init__(self, plot_type=PLOT_TYPE, chunk_seconds=60.0):
        self.plot_type = plot_type
        self.chunk_ns = int(chunk_seconds * 1e9)
        self.reset()

    def reset(self):
        self.samples = []
        self.mic_chunks = []
        self.start_ns = None
        self.latest_imu_ns = None
        self.latest_mic_ns = None
        self.chunks_written = 0

    def add_sample(self, sample):
        self.samples.append(sample)
        if self.start_ns is None:
            self.start_ns = sample[0]
        if self.latest_imu_ns is None or sample[0] > self.latest_imu_ns:
            self.latest_imu_ns = sample[0]

    def add_mic_chunk(self, timestamp_ns, sample_rate, pcm_data):
        frame_count = len(pcm_data) // MIC_BYTES_PER_FRAME
        duration_ns = round(frame_count * 1_000_000_000 / sample_rate)
        chunk_end_ns = timestamp_ns + duration_ns
        self.mic_chunks.append({"start_ns": timestamp_ns, "end_ns": chunk_end_ns,
                                "sample_rate": sample_rate, "pcm": pcm_data})
        if self.start_ns is None:
            self.start_ns = timestamp_ns
        if self.latest_mic_ns is None or chunk_end_ns > self.latest_mic_ns:
            self.latest_mic_ns = chunk_end_ns

    def maybe_flush(self, mode, force=False):
        """Write one chunk when both streams cover a whole chunk_seconds of data."""
        if self.start_ns is None or self.latest_imu_ns is None or self.latest_mic_ns is None:
            return
        available_ns = min(self.latest_imu_ns, self.latest_mic_ns) - self.start_ns
        if available_ns < (0 if force else self.chunk_ns):
            return
        span_end = self.start_ns + (available_ns if force else self.chunk_ns)

        samples = [row for row in self.samples if self.start_ns <= row[0] < span_end]
        mic_pcm, coverage = extract_microphone_window(self.mic_chunks, self.start_ns, span_end)
        if not samples or len(mic_pcm) < MIC_BYTES_PER_FRAME:
            self._drop_until(span_end)
            return

        sidecar = build_sidecar(mode, "stream", (self.start_ns, span_end), (self.start_ns, span_end),
                                coverage, self.start_ns, samples,
                                notes=f"stream chunk {self.chunks_written + 1}")
        try:
            recording_id, csv_path, wav_path, _json = save_recording_pair(
                self.plot_type, mode, samples, mic_pcm, sidecar)
        except (OSError, ValueError, wave.Error) as error:
            print(f"Could not save stream chunk: {error}")
            COUNTERS["save_failed"] += 1
            self._drop_until(span_end)
            return
        COUNTERS["saved_stream"] += 1
        self.chunks_written += 1
        print(f"Saved stream chunk {recording_id:04d} ({(span_end - self.start_ns) / 1e9:.1f} s, "
              f"coverage {coverage * 100:.1f}%) -> {csv_path}")
        self._drop_until(span_end)

    def _drop_until(self, span_end):
        self.samples = [row for row in self.samples if row[0] >= span_end]
        self.mic_chunks = [c for c in self.mic_chunks if c["end_ns"] > span_end]
        self.start_ns = span_end
        if self.latest_imu_ns is not None and self.latest_imu_ns < span_end:
            self.latest_imu_ns = span_end


# =============================================================================
# Detection
# =============================================================================


def calculate_derivative(timestamp_ns, values, previous_timestamp_ns, previous_values):
    """Calculate dX/dt, dY/dt and dZ/dt from consecutive readings."""
    if previous_timestamp_ns is None or timestamp_ns <= previous_timestamp_ns:
        return (float("nan"),) * 3
    elapsed_seconds = (timestamp_ns - previous_timestamp_ns) / 1_000_000_000
    return tuple((current - previous) / elapsed_seconds
                 for current, previous in zip(values, previous_values))


def threshold_detected(derivatives, sample_index):
    """Return True when any derivative axis exceeds the detection threshold."""
    return any(math.isfinite(axis[sample_index]) and abs(axis[sample_index]) > THRESHOLD
               for axis in derivatives)


class RuntimeState:
    """Everything the main loop mutates: mode, detectors, stream writer, request counters."""

    def __init__(self):
        self.mode = normalise_mode(ARGS.mode or "right")
        self.plot_type = PLOT_TYPE
        self.tap_detector = FftTapDetector(FFT_PARAMS)
        self.slide_detector = SlideDetector(SLIDE_PARAMS)
        self.slide_detector.enabled = is_slide_mode(self.mode)
        self.stream_writer = StreamWriter(PLOT_TYPE, ARGS.stream_chunk_seconds)
        self.conn = None          # last client that sent data (slide dumps answer on it)
        self.remove_requests = 0
        self.saves_requested = 0

    def set_mode(self, mode):
        mode = normalise_mode(mode)
        if mode == self.mode:
            return
        self.flush_stream()
        self.mode = mode
        self.tap_detector.reset()
        self.slide_detector.enabled = is_slide_mode(mode)
        self.slide_detector.reset_state(keep_floor=True)
        self.stream_writer.reset()
        print(f"Mode -> {mode}  (class {mode_class(mode)}, trigger {mode_trigger(mode)})")

    def flush_stream(self):
        """Write the (partial) stream tail — used when the mode changes, so no data is lost."""
        if is_stream_mode(self.mode):
            self.stream_writer.maybe_flush(self.mode, force=True)

    def drop_stream_tail(self):
        """On exit, report the incomplete tail instead of writing a short chunk."""
        if not is_stream_mode(self.mode):
            return
        writer = self.stream_writer
        if writer.start_ns is None or writer.latest_mic_ns is None:
            return
        available = (min(writer.latest_imu_ns or 0, writer.latest_mic_ns) - writer.start_ns) / 1e9
        if available > 0:
            print(f"Dropped {available:.1f} s of incomplete stream data on exit "
                  f"(switch mode instead of quitting to keep it).")


def process_mic_chunk(state, recorder, timestamp_ns, sample_rate, pcm_data, plot=None):
    """Feed the audio to the capture history, the floor tracker and the slide detector."""
    if sample_rate != MIC_SAMPLE_RATE_HZ:
        return False
    recorder.add_mic_chunk(timestamp_ns, MIC_SAMPLE_RATE_HZ, pcm_data)
    if is_stream_mode(state.mode):
        state.stream_writer.add_mic_chunk(timestamp_ns, MIC_SAMPLE_RATE_HZ, pcm_data)

    events = state.slide_detector.feed(timestamp_ns, pcm_data)
    floors = state.slide_detector.last_floor
    if state.slide_detector.floor.has_history:
        CURRENT_FLOORS["L"] = float(floors[0])
        CURRENT_FLOORS["R"] = float(floors[-1])

    for event in events:
        if not is_slide_mode(state.mode):
            continue
        recorder.start_slide_capture(event, state.conn, state.mode)
    if plot is not None:
        plot.add_mic_frame(state.slide_detector)
    return False


def process_sensor_sample(sample, conn, plot, recorder, state, detector_state):
    """Update the graph and run the detector selected by the current mode."""
    timestamp_ns, sensor, x, y, z = sample
    if conn is not None:
        state.conn = conn

    # Recording always receives all sensors, not only the detection sensor.
    recorder.add_sample(sample)
    if is_stream_mode(state.mode):
        state.stream_writer.add_sample(sample)

    if sensor != DETECTION_SENSOR:
        return False

    values = (x, y, z)
    derivatives = calculate_derivative(
        timestamp_ns, values,
        detector_state["previous_timestamp_ns"], detector_state["previous_values"])
    detector_state["previous_timestamp_ns"] = timestamp_ns
    detector_state["previous_values"] = values

    plot.add_sample(timestamp_ns, values, derivatives)

    if not is_tap_mode(state.mode):
        return True

    if PLOT_TYPE == "fft":
        if len(plot.timestamps_ns) < FFT_MIN_SAMPLES:
            return True
        if plot.timestamps_ns[-1] - plot.timestamps_ns[0] < FFT_WARMUP_SECONDS * 1e9:
            return True        # warm-up: not enough real spectrum yet
        area_data = plot.calculate_fft_areas()
        if area_data is None:
            return True
        plot.add_fft_metrics(timestamp_ns, area_data)
        if not state.tap_detector.push(area_data):
            return True
        detected_timestamp_ns = plot.timestamps_ns[-1]
    else:
        if len(plot.times) < 5:
            return True
        center_index = len(plot.times) - 3
        if detector_state["cooldown"] > 0:
            detector_state["cooldown"] -= 1
            return True
        if not threshold_detected(plot.derivatives, center_index):
            return True
        detected_timestamp_ns = plot.timestamps_ns[center_index]
        if PLOT_TYPE == "derivative":
            plot.annotate_mode(center_index, plot.derivatives)
        detector_state["cooldown"] = COOLDOWN_SAMPLES

    recorder.start_tap_capture(detected_timestamp_ns, conn, state.mode)
    return True


# =============================================================================
# Live plotting
# =============================================================================


class LivePlot:
    """FFT panels, the FFT metrics panel and the microphone band-energy ratio panel."""

    def __init__(self, state):
        self.state = state
        plt.ion()
        # Clear every default matplotlib key binding (they differ between versions and would
        # otherwise steal digits / letters from the mode hotkeys).
        for key in list(plt.rcParams):
            if key.startswith("keymap.") and isinstance(plt.rcParams[key], list):
                plt.rcParams[key] = []

        self.show_fft_metrics = PLOT_TYPE == "fft" and PLOT_FFT_METRICS_OVER_TIME
        panels = 3 + (1 if self.show_fft_metrics else 0) + 1
        self.figure, self.axes = plt.subplots(panels, 1, sharex=False, figsize=PLOT_SIZE)
        self.sensor_axes = self.axes[:3]
        cursor = 3
        self.metric_axis = None
        if self.show_fft_metrics:
            self.metric_axis = self.axes[cursor]
            cursor += 1
        self.mic_axis = self.axes[cursor]

        plot_titles = {"raw": "raw values", "derivative": "derivative", "fft": "FFT magnitude"}
        self.figure.suptitle(f"TapNet v10 server — mode: {state.mode}  ({mode_class(state.mode)})")

        self.lines = []
        self.fft_area_labels = []
        for axis_index, axis in enumerate(self.sensor_axes):
            self.lines.append(axis.plot([], [])[0])
            axis_name = "XYZ"[axis_index]
            if PLOT_TYPE == "derivative":
                axis.set_ylabel(f"d{axis_name}/dt")
                axis.set_ylim(-PLOT_Y_LIMIT, PLOT_Y_LIMIT)
            elif PLOT_TYPE == "raw":
                axis.set_ylabel(axis_name)
                axis.set_ylim(-PLOT_Y_LIMIT, PLOT_Y_LIMIT)
            else:
                axis.set_ylabel(f"{axis_name} amplitude")
                axis.set_ylim(0, FFT_Y_LIMIT)
                axis.set_xlim(0, FFT_MAX_FREQUENCY_HZ)
                self.fft_area_labels.append(axis.text(
                    0.98, 0.95, "High-band area: waiting for data",
                    transform=axis.transAxes, ha="right", va="top", fontsize=8,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"}))
            axis.grid(True)

        self.combined_ratio_label = None
        if PLOT_TYPE == "fft":
            for axis in self.sensor_axes:
                axis.set_xlabel("Frequency (Hz)")
            self.combined_ratio_label = self.axes[0].text(
                0.02, 0.95, "Combined high-band ratio: waiting for data",
                transform=self.axes[0].transAxes, ha="left", va="top", fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
        else:
            self.sensor_axes[-1].set_xlabel("Time (s)")

        self.metric_start_ns = None
        self.metric_times, self.metric_high_areas = [], []
        self.metric_total_areas, self.metric_ratios = [], []
        if self.metric_axis is not None:
            self.metric_axis.set_title("Combined X+Y+Z FFT areas and ratio over time")
            self.metric_axis.set_ylabel("Area (amplitude × Hz)")
            self.metric_axis.set_xlabel("Time (s)")
            self.metric_axis.grid(True)
            self.metric_high_line = self.metric_axis.plot([], [], label=f"High-band area (≥ {FFT_AREA_START_HZ:g} Hz)")[0]
            self.metric_total_line = self.metric_axis.plot([], [], label=f"Total area (0–{FFT_MAX_FREQUENCY_HZ:g} Hz)")[0]
            self.metric_ratio_axis = self.metric_axis.twinx()
            self.metric_ratio_axis.set_ylabel("High-band / total (%)")
            self.metric_ratio_axis.set_ylim(0, 100)
            self.metric_ratio_line = self.metric_ratio_axis.plot([], [], linestyle="--", label="Area ratio")[0]
            self.metric_axis.axhline(FFT_TAP_AREA_SUM_THRESHOLD, linestyle=":",
                                     label=f"High-band area threshold ({FFT_TAP_AREA_SUM_THRESHOLD:g})")
            self.metric_ratio_axis.axhline(FFT_TAP_AREA_RATIO_THRESHOLD, linestyle=":",
                                           label=f"Ratio threshold ({FFT_TAP_AREA_RATIO_THRESHOLD:g}%)")
            handles = [self.metric_high_line, self.metric_total_line, self.metric_ratio_line]
            self.metric_axis.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=8)

        # microphone ratio panel
        self.mic_axis.set_title(f"Microphone 1.0–7.5 kHz band ratio r (slide detector), "
                                f"R_HI {SLIDE_PARAMS.r_hi:g} / R_LO {SLIDE_PARAMS.r_lo:g}")
        self.mic_axis.set_ylabel("r = max_c(e_c / floor_c)")
        self.mic_axis.set_xlabel("Time (s)")
        self.mic_axis.grid(True)
        self.mic_times, self.mic_values = [], []
        self.mic_line = self.mic_axis.plot([], [], lw=1.0)[0]
        self.mic_axis.axhline(SLIDE_PARAMS.r_hi, color="tab:red", linestyle=":", label="R_HI")
        self.mic_axis.axhline(SLIDE_PARAMS.r_lo, color="tab:orange", linestyle=":", label="R_LO")
        self.mic_axis.legend(loc="upper left", fontsize=8)
        self.mic_status = self.mic_axis.text(
            0.99, 0.95, "state: IDLE", transform=self.mic_axis.transAxes, ha="right", va="top",
            fontsize=8, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})

        self.times = []
        self.timestamps_ns = []
        self.values = [[], [], []]
        self.derivatives = [[], [], []]
        self.annotations = []
        self.window_start_ns = None
        self.last_mic_frame_ns = None
        self.mic_start_ns = None

        self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.figure.tight_layout()
        plt.show(block=False)

    # -- hotkeys
    def on_key(self, event):
        key = (event.key or "").lower()
        if key in HOTKEY_MODES:
            self.state.set_mode(HOTKEY_MODES[key])
            self.figure.suptitle(f"TapNet v10 server — mode: {self.state.mode}  "
                                 f"({mode_class(self.state.mode)})")
            self.clear_window()
        elif key in HOTKEY_EXTRA:
            self.state.set_mode(HOTKEY_EXTRA[key])
            self.figure.suptitle(f"TapNet v10 server — mode: {self.state.mode}  "
                                 f"({mode_class(self.state.mode)})")
            self.clear_window()
        elif key in HOTKEY_STREAMS:
            self.state.set_mode(f"stream_{HOTKEY_STREAMS[key]}")
            self.figure.suptitle(f"TapNet v10 server — mode: {self.state.mode}  "
                                 f"({mode_class(self.state.mode)})")
            self.clear_window()
        elif key == "q":
            plt.close(self.figure)

    # -- sensor samples
    def add_sample(self, timestamp_ns, values, derivatives):
        if self.window_start_ns is None:
            self.window_start_ns = timestamp_ns
        time_seconds = (timestamp_ns - self.window_start_ns) / 1_000_000_000

        if PLOT_TYPE == "fft":
            cutoff_ns = timestamp_ns - int(FFT_WINDOW_SECONDS * 1_000_000_000)
            while self.timestamps_ns and self.timestamps_ns[0] < cutoff_ns:
                self.timestamps_ns.pop(0)
                self.times.pop(0)
                for axis in range(3):
                    self.values[axis].pop(0)
                    self.derivatives[axis].pop(0)
        elif time_seconds >= PLOT_WINDOW_SECONDS:
            self.clear_window()
            self.window_start_ns = timestamp_ns
            time_seconds = 0.0

        self.times.append(time_seconds)
        self.timestamps_ns.append(timestamp_ns)
        for axis in range(3):
            self.values[axis].append(values[axis])
            self.derivatives[axis].append(derivatives[axis])

    def clear_window(self):
        self.times.clear()
        self.timestamps_ns.clear()
        for axis in range(3):
            self.values[axis].clear()
            self.derivatives[axis].clear()
        for annotation in self.annotations:
            annotation.remove()
        self.annotations.clear()

    def annotate_mode(self, sample_index, derivatives):
        if PLOT_TYPE != "derivative":
            return
        axis_index = max(range(3), key=lambda axis: abs(derivatives[axis][sample_index])
                         if math.isfinite(derivatives[axis][sample_index]) else -1)
        annotation = self.axes[axis_index].annotate(
            self.state.mode, xy=(self.times[sample_index], derivatives[axis_index][sample_index]),
            xytext=(6, 10), textcoords="offset points", arrowprops={"arrowstyle": "->"}, fontsize=8)
        self.annotations.append(annotation)

    # -- microphone ratio
    def add_mic_frame(self, detector):
        if detector.last_frame_ns is None:
            return
        t_ns, ratio = detector.trace[-1]
        if self.last_mic_frame_ns is not None and t_ns <= self.last_mic_frame_ns:
            return
        self.last_mic_frame_ns = t_ns
        if not self.mic_times:
            self.mic_start_ns = t_ns
        self.mic_times.append((t_ns - self.mic_start_ns) / 1e9)
        self.mic_values.append(min(ratio, 100.0))
        cutoff = self.mic_times[-1] - MIC_TRACE_SECONDS
        while self.mic_times and self.mic_times[0] < cutoff:
            self.mic_times.pop(0)
            self.mic_values.pop(0)

    # -- FFT helpers (shared with the detector)
    def calculate_fft(self, axis_index):
        return compute_fft_spectrum(self.timestamps_ns, self.values[axis_index], FFT_MIN_SAMPLES)

    @staticmethod
    def integrate_fft_area(frequencies, amplitude, lower_hz, upper_hz):
        return integrate_area(frequencies, amplitude, lower_hz, upper_hz)

    def calculate_fft_areas(self):
        return fft_tap_areas(self.timestamps_ns, self.values[0], self.values[1], self.values[2],
                             FFT_PARAMS)

    def add_fft_metrics(self, timestamp_ns, area_data):
        if not self.show_fft_metrics or area_data is None:
            return
        high_band_sum = sum(item[0] for item in area_data)
        total_area_sum = sum(item[1] for item in area_data)
        ratio_percent = 100.0 * high_band_sum / total_area_sum if total_area_sum > 0.0 else 0.0
        if self.metric_start_ns is None:
            self.metric_start_ns = timestamp_ns
        time_seconds = (timestamp_ns - self.metric_start_ns) / 1_000_000_000
        self.metric_times.append(time_seconds)
        self.metric_high_areas.append(high_band_sum)
        self.metric_total_areas.append(total_area_sum)
        self.metric_ratios.append(ratio_percent)
        cutoff_time = time_seconds - PLOT_WINDOW_SECONDS
        while self.metric_times and self.metric_times[0] < cutoff_time:
            self.metric_times.pop(0)
            self.metric_high_areas.pop(0)
            self.metric_total_areas.pop(0)
            self.metric_ratios.pop(0)

    def update(self):
        area_data = self.calculate_fft_areas() if PLOT_TYPE == "fft" else None

        for axis in range(3):
            if PLOT_TYPE == "fft":
                x_values, y_values = self.calculate_fft(axis)
                self.lines[axis].set_data(x_values, y_values)
                self.sensor_axes[axis].set_xlim(0, FFT_MAX_FREQUENCY_HZ)
                self.sensor_axes[axis].set_ylim(0, FFT_Y_LIMIT)
                if area_data is None:
                    self.fft_area_labels[axis].set_text("High-band / total area: insufficient data")
                else:
                    high_band_area, total_area = area_data[axis]
                    ratio = 100.0 * high_band_area / total_area if total_area > 0.0 else None
                    ratio_text = f"Ratio: {ratio:.1f}%" if ratio is not None else "Ratio: n/a"
                    self.fft_area_labels[axis].set_text(
                        f"Area > {FFT_AREA_START_HZ:g} Hz: {high_band_area:.4f}\n"
                        f"Total area (0–{FFT_MAX_FREQUENCY_HZ:g} Hz): {total_area:.4f}\n{ratio_text}")
            else:
                data = self.derivatives if PLOT_TYPE == "derivative" else self.values
                self.lines[axis].set_data(self.times, data[axis])
                self.sensor_axes[axis].set_xlim(0, PLOT_WINDOW_SECONDS)
                self.sensor_axes[axis].set_ylim(-PLOT_Y_LIMIT, PLOT_Y_LIMIT)

        if PLOT_TYPE == "fft" and self.combined_ratio_label is not None:
            if area_data is None:
                self.combined_ratio_label.set_text("Combined high-band ratio: insufficient data")
            else:
                high_sum = sum(item[0] for item in area_data)
                total_sum = sum(item[1] for item in area_data)
                ratio = 100.0 * high_sum / total_sum if total_sum > 0.0 else float("nan")
                self.combined_ratio_label.set_text(
                    f"Combined high-band area: {high_sum:.4f} "
                    f"(threshold: {FFT_TAP_AREA_SUM_THRESHOLD:g})\n"
                    f"Combined ratio: {ratio:.1f}% "
                    f"(threshold: {FFT_TAP_AREA_RATIO_THRESHOLD:.1f}%)")

        if self.metric_axis is not None and self.metric_times:
            self.metric_high_line.set_data(self.metric_times, self.metric_high_areas)
            self.metric_total_line.set_data(self.metric_times, self.metric_total_areas)
            self.metric_ratio_line.set_data(self.metric_times, self.metric_ratios)
            latest = self.metric_times[-1]
            left = max(0.0, latest - PLOT_WINDOW_SECONDS)
            self.metric_axis.set_xlim(left, max(PLOT_WINDOW_SECONDS, latest))
            self.metric_ratio_axis.set_xlim(left, max(PLOT_WINDOW_SECONDS, latest))
            self.metric_axis.relim()
            self.metric_axis.autoscale_view(scalex=False, scaley=True)
            self.metric_ratio_axis.set_ylim(0, 100)

        if self.mic_times:
            self.mic_line.set_data(self.mic_times, self.mic_values)
            latest = self.mic_times[-1]
            left = max(0.0, latest - MIC_TRACE_SECONDS)
            self.mic_axis.set_xlim(left, max(MIC_TRACE_SECONDS, latest))
            top = max(SLIDE_PARAMS.r_hi * 2.0, min(max(self.mic_values[-200:] or [1.0]) * 1.2, 100.0))
            self.mic_axis.set_ylim(0, max(top, SLIDE_PARAMS.r_hi * 1.5))
            detector = self.state.slide_detector
            self.mic_status.set_text(
                f"state: {detector.state}   r={detector.last_r:.1f}   "
                f"accepted {detector.accepted}  short {detector.rejected_short}  "
                f"long {detector.rejected_long}")

        self.figure.canvas.draw_idle()


# =============================================================================
# Main processing loop
# =============================================================================


def print_counters(state):
    print(f"[{time.strftime('%H:%M:%S')}] mode={state.mode} | saved tap {COUNTERS['saved_tap']}, "
          f"slide {COUNTERS['saved_slide']}, stream {COUNTERS['saved_stream']} | "
          f"slides accepted {state.slide_detector.accepted} "
          f"rejected_short {COUNTERS['rejected_short'] + state.slide_detector.rejected_short} "
          f"rejected_long {COUNTERS['rejected_long'] + state.slide_detector.rejected_long} | "
          f"floors L {CURRENT_FLOORS['L']} R {CURRENT_FLOORS['R']}", flush=True)


def total_saves():
    return COUNTERS["saved_tap"] + COUNTERS["saved_slide"] + COUNTERS["saved_stream"]


def run(state, plot, recorder, events):
    detector_state = {"previous_timestamp_ns": None, "previous_values": None,
                      "cooldown": 0, "fft_armed": True}
    running = {"value": True}

    def stop(_signum=None, _frame=None):
        running["value"] = False

    signal.signal(signal.SIGINT, stop)
    try:
        signal.signal(signal.SIGTERM, stop)
    except (AttributeError, ValueError):
        pass

    next_counter = time.monotonic() + COUNTER_INTERVAL_SECONDS
    completed_since_counter = 0

    while running["value"]:
        start = time.monotonic()
        changed = False

        while True:
            try:
                event = events.get(timeout=0 if HEADLESS else 0.0)
            except queue.Empty:
                break

            kind = event[0]
            if kind == "remove_last":
                handle_remove_command(event[1], state.mode)
                continue
            if kind == "mic":
                _, _conn, mic_chunk = event
                process_mic_chunk(state, recorder, *mic_chunk[:3], plot=plot)
                continue
            _, conn, sample = event
            changed |= process_sensor_sample(sample, conn, plot, recorder, state, detector_state)

        if is_stream_mode(state.mode):
            state.stream_writer.maybe_flush(state.mode)

        if total_saves() != completed_since_counter:
            completed_since_counter = total_saves()
            if ARGS.exit_after_saves and total_saves() >= ARGS.exit_after_saves:
                print(f"Exit after {total_saves()} saved recording(s).")
                break

        now = time.monotonic()
        if now >= next_counter:
            next_counter = now + COUNTER_INTERVAL_SECONDS
            if not ARGS.quiet:
                print_counters(state)

        if HEADLESS:
            if events.empty():
                time.sleep(0.005)
        else:
            if changed:
                plot.update()
            plt.pause(PLOT_REFRESH_SECONDS)
            if not plt.fignum_exists(plot.figure.number):
                break

    state.drop_stream_tail()


def main():
    events = queue.Queue()
    state = RuntimeState()
    recorder = CaptureManager(PLOT_TYPE)
    plot = LivePlot(state)

    receiver = threading.Thread(target=receive_connections, args=(events,), daemon=True,
                                name="TCP-Receiver")
    receiver.start()

    print("=" * 78)
    print(f"TapNet v10 slide-capable server | session {SESSION} | phone {PHONE} | operator {OPERATOR}")
    print(f"Detection sensor: {DETECTION_SENSOR} | plot: {PLOT_TYPE}")
    print(f"Recording mode: {state.mode} ({mode_class(state.mode)})")
    motion_directory, mic_directory = recording_directories(PLOT_TYPE, state.mode)
    print(f"Motion recordings: {motion_directory}")
    print(f"Microphone recordings: {mic_directory}")
    print(f"Tap windows:  IMU -{TAP_IMU_BEFORE_MS}..+{TAP_IMU_AFTER_MS} ms, "
          f"mic -{TAP_MIC_BEFORE_MS}..+{TAP_MIC_AFTER_MS} ms")
    print(f"Slide windows: IMU+mic onset-{SLIDE_PRE_MS} ms .. end+{SLIDE_POST_MS} ms")
    print("Slide detector: " + ", ".join(f"{k}={v}" for k, v in SLIDE_PARAMS.to_sidecar().items()))
    print("FFT tap conditions: "
          f"high-band area > {FFT_TAP_AREA_SUM_THRESHOLD:g} AND "
          f"high-band / total area ratio > {FFT_TAP_AREA_RATIO_THRESHOLD:.1f}% "
          f"(cutoff: {FFT_AREA_START_HZ:g} Hz, range: 0–{FFT_MAX_FREQUENCY_HZ:g} Hz)")
    print("Hotkeys: " + ", ".join(f"{k}={v}" for k, v in sorted(HOTKEY_MODES.items()))
          + (" | " + ", ".join(f"{k}={v}" for k, v in HOTKEY_EXTRA.items()) if HOTKEY_EXTRA else "")
          + " | " + ", ".join(f"{k}=stream_{v}" for k, v in sorted(HOTKEY_STREAMS.items()))
          + " | q=quit")
    print("=" * 78, flush=True)

    run(state, plot, recorder, events)


if __name__ == "__main__":
    main()
