import base64
import binascii
import csv
import math
import os
import queue
import re
import socket
import threading
import wave
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


# =============================================================================
# Configuration
# =============================================================================

# Network
HOST = "0.0.0.0"
PORT = 5000

# Tap detection
MODE = "phone_on_table_reject"                 # Folder name for recordings: right, left, top, ...
DETECTION_SENSOR = "accel"      # "accel" or "gyro"
THRESHOLD = 20                # Threshold applied to the sensor derivative
COOLDOWN_SAMPLES = 10           # Ignore this many detection-sensor samples after a tap

# Recording windows
CAPTURE_BEFORE_MS = 50             # IMU/motion-sensor data before the detected tap
CAPTURE_AFTER_MS = 50              # IMU/motion-sensor data after the detected tap
MIC_CAPTURE_AFTER_MS = 400         # Microphone data from detection time to +400 ms
HISTORY_SECONDS = 1.0              # Recent sensor/audio history retained for capture
RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
MOTION_RECORDING_FOLDER = "motion_sensors"  # accel + gyro + magnetometer CSV
MIC_RECORDING_FOLDER = "mic"                 # microphone WAV

# Live plot and detection mode
PLOT_TYPE = "fft"                  # Options: "raw", "derivative", "fft"
PLOT_WINDOW_SECONDS = 10           # Time-domain graph width (raw / derivative)
PLOT_Y_LIMIT = 2000                # Fixed time-domain range: -2000 to +2000

# FFT settings (FFT is calculated from raw sensor values)
FFT_WINDOW_SECONDS = 0.1           # Use the most recent 0.1 seconds of samples
FFT_MAX_FREQUENCY_HZ = 200         # Display frequencies from 0 to 200 Hz
FFT_Y_LIMIT = 1                    # Fixed FFT amplitude range: 0 to 1
FFT_MIN_SAMPLES = 8                # Minimum samples required before showing FFT
FFT_AREA_START_HZ = 50             # Integrate FFT magnitude from this frequency upward
FFT_TAP_AREA_SUM_THRESHOLD = 15.0  # Minimum combined X+Y+Z high-band area
FFT_TAP_AREA_RATIO_THRESHOLD = 15.0  # Minimum high-band / total area ratio (%)

# Microphone stream: interleaved stereo, signed 16-bit PCM at 16 kHz.
MIC_SAMPLE_RATE_HZ = 16000
MIC_CHANNELS = 2
MIC_SAMPLE_WIDTH_BYTES = 2
MIC_BYTES_PER_FRAME = MIC_CHANNELS * MIC_SAMPLE_WIDTH_BYTES
MIC_CHUNK_DURATION_MS = 100

# In FFT mode, optionally add a fourth graph showing the combined areas and
# their ratio over time. The graph uses PLOT_WINDOW_SECONDS as its time span.
PLOT_FFT_METRICS_OVER_TIME = True

PLOT_REFRESH_SECONDS = 0.05
PLOT_SIZE = (10, 7)

# Sensor names accepted from Android
SENSORS = {"accel", "gyro", "mag"}


# =============================================================================
# Network input and Android protocol
# =============================================================================


def send_response(conn, message):
    """Send one newline-terminated response to Android."""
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

    sample = (timestamp_ns, row[1], x, y, z)
    events.put(("sample", conn, sample))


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
    """Return the paired motion-sensor CSV and microphone WAV directories."""
    safe_plot_type = _safe_folder_name(plot_type, "PLOT_TYPE")
    safe_mode = _safe_folder_name(mode, "MODE")
    plot_directory = RECORDINGS_DIR / safe_plot_type

    motion_directory = plot_directory / MOTION_RECORDING_FOLDER / safe_mode
    mic_directory = plot_directory / MIC_RECORDING_FOLDER / safe_mode
    return motion_directory, mic_directory


def existing_recording_indices(plot_type, mode):
    """Return numeric IDs found in either side of the paired recording."""
    motion_directory, mic_directory = recording_directories(plot_type, mode)
    indices = set()

    for path in motion_directory.glob("*.csv"):
        if path.stem.isdigit():
            indices.add(int(path.stem))
    for path in mic_directory.glob("*.wav"):
        if path.stem.isdigit():
            indices.add(int(path.stem))

    return indices


def next_recording_index(plot_type, mode):
    """Choose one shared four-digit ID for the CSV and WAV files."""
    return max(existing_recording_indices(plot_type, mode), default=0) + 1


def save_recording_pair(plot_type, mode, samples, mic_pcm):
    """Save one synchronized motion CSV and microphone WAV using the same ID."""
    if not samples:
        raise ValueError("No motion-sensor samples found in the IMU capture window")
    if not mic_pcm:
        raise ValueError("No microphone data found in the microphone capture window")
    if len(mic_pcm) % MIC_BYTES_PER_FRAME != 0:
        raise ValueError("Microphone PCM data has an incomplete stereo frame")

    motion_directory, mic_directory = recording_directories(plot_type, mode)
    motion_directory.mkdir(parents=True, exist_ok=True)
    mic_directory.mkdir(parents=True, exist_ok=True)

    recording_id = next_recording_index(plot_type, mode)
    filename = f"{recording_id:04d}"
    csv_path = motion_directory / f"{filename}.csv"
    wav_path = mic_directory / f"{filename}.wav"
    csv_temp = motion_directory / f".{filename}.csv.tmp"
    wav_temp = mic_directory / f".{filename}.wav.tmp"

    ordered_samples = sorted(samples, key=lambda sample: sample[0])
    try:
        with csv_temp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["t_ns", "sensor", "x", "y", "z"])
            writer.writerows(ordered_samples)

        with wave.open(str(wav_temp), "wb") as wav_file:
            wav_file.setnchannels(MIC_CHANNELS)
            wav_file.setsampwidth(MIC_SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(MIC_SAMPLE_RATE_HZ)
            wav_file.writeframes(mic_pcm)

        # Publish both files only after both temporary files have been written.
        os.replace(csv_temp, csv_path)
        os.replace(wav_temp, wav_path)
    except Exception:
        for path in (csv_temp, wav_temp, csv_path, wav_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    return recording_id, csv_path, wav_path


def remove_last_recording_pair(plot_type, mode):
    """Delete the largest-numbered motion CSV and matching microphone WAV."""
    indices = existing_recording_indices(plot_type, mode)
    if not indices:
        return None

    recording_id = max(indices)
    motion_directory, mic_directory = recording_directories(plot_type, mode)
    filename = f"{recording_id:04d}"
    paths = (
        motion_directory / f"{filename}.csv",
        mic_directory / f"{filename}.wav",
    )

    removed_paths = []
    for path in paths:
        if path.exists():
            path.unlink()
            removed_paths.append(path)

    return recording_id, removed_paths


def handle_remove_command(conn):
    """Remove the latest paired recording and acknowledge the result."""
    try:
        removed = remove_last_recording_pair(PLOT_TYPE, MODE)
    except (OSError, ValueError) as error:
        print(f"Could not remove recording pair: {error}")
        send_response(conn, "REMOVE_FAILED")
        return

    if removed is None:
        print(f"No recordings to remove in mode '{MODE}'")
        send_response(conn, "NO_SAMPLE_TO_REMOVE")
    else:
        recording_id, paths = removed
        print(f"Removed recording {recording_id:04d}: {paths}")
        send_response(conn, "TAP_REMOVED")


# =============================================================================
# Capture window management
# =============================================================================


class CaptureManager:
    """Buffer synchronized motion and audio streams and save tap-centered pairs."""

    def __init__(self):
        self.history = []
        self.mic_history = []
        self.pending = []
        self.latest_timestamp_ns = None
        self.latest_mic_end_ns = None
        self.before_ns = int(CAPTURE_BEFORE_MS * 1_000_000)
        self.after_ns = int(CAPTURE_AFTER_MS * 1_000_000)
        self.mic_after_ns = int(MIC_CAPTURE_AFTER_MS * 1_000_000)
        self.history_ns = int(HISTORY_SECONDS * 1_000_000_000)

        longest_capture_ns = max(self.before_ns, self.mic_after_ns)
        if self.history_ns <= longest_capture_ns:
            raise ValueError(
                "HISTORY_SECONDS must exceed the longest configured capture window"
            )

    def add_sample(self, sample):
        """Add one IMU/motion-sensor row and maintain its rolling history."""
        self.history.append(sample)
        timestamp_ns = sample[0]

        if self.latest_timestamp_ns is None or timestamp_ns > self.latest_timestamp_ns:
            self.latest_timestamp_ns = timestamp_ns

        cutoff_ns = self.latest_timestamp_ns - self.history_ns
        self.history = [row for row in self.history if row[0] >= cutoff_ns]
        self.save_ready_captures()

    def add_mic_chunk(self, timestamp_ns, sample_rate, pcm_data):
        """Add a microphone chunk with its timestamp for the first audio frame."""
        if sample_rate != MIC_SAMPLE_RATE_HZ:
            return
        if not pcm_data or len(pcm_data) % MIC_BYTES_PER_FRAME != 0:
            return

        # A frame contains one sample from each channel (L, R).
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
        self.mic_history = [
            chunk for chunk in self.mic_history if chunk["end_ns"] >= cutoff_ns
        ]
        self.save_ready_captures()

    def start_capture(self, timestamp_ns, conn):
        """Schedule IMU (-50..+50 ms) and microphone (0..+400 ms) captures."""
        self.pending.append({
            "plot_type": PLOT_TYPE,
            "mode": MODE,
            "imu_start_ns": timestamp_ns - self.before_ns,
            "imu_end_ns": timestamp_ns + self.after_ns,
            "mic_start_ns": timestamp_ns,
            "mic_end_ns": timestamp_ns + self.mic_after_ns,
            "conn": conn,
        })
        send_response(conn, "TAP_DETECTED")
        print(
            f"Tap detected at {timestamp_ns}; motion sensors: "
            f"-{CAPTURE_BEFORE_MS}..+{CAPTURE_AFTER_MS} ms; microphone: "
            f"0..+{MIC_CAPTURE_AFTER_MS} ms; mode={MODE}, plot={PLOT_TYPE}"
        )
        self.save_ready_captures()

    @staticmethod
    def extract_microphone_window(chunks, start_ns, end_ns):
        """Place chunk samples on a fixed 16 kHz timeline for the requested window.

        Any missing positions are zero-filled. Coverage is returned so gaps can
        be reported rather than silently hidden.
        """
        frame_count = round(
            (end_ns - start_ns) * MIC_SAMPLE_RATE_HZ / 1_000_000_000
        )
        output = bytearray(frame_count * MIC_BYTES_PER_FRAME)
        covered = bytearray(frame_count)

        for chunk in sorted(chunks, key=lambda item: item["start_ns"]):
            if chunk["sample_rate"] != MIC_SAMPLE_RATE_HZ:
                continue

            chunk_frames = len(chunk["pcm"]) // MIC_BYTES_PER_FRAME
            chunk_target_start = round(
                (chunk["start_ns"] - start_ns)
                * MIC_SAMPLE_RATE_HZ / 1_000_000_000
            )
            source_start = max(0, -chunk_target_start)
            destination_start = max(0, chunk_target_start)
            copy_frames = min(
                chunk_frames - source_start,
                frame_count - destination_start,
            )
            if copy_frames <= 0:
                continue

            # Copy complete interleaved L/R frames so channels stay aligned.
            source_byte_start = source_start * MIC_BYTES_PER_FRAME
            destination_byte_start = destination_start * MIC_BYTES_PER_FRAME
            copy_bytes = copy_frames * MIC_BYTES_PER_FRAME
            output[
                destination_byte_start:destination_byte_start + copy_bytes
            ] = chunk["pcm"][source_byte_start:source_byte_start + copy_bytes]
            covered[destination_start:destination_start + copy_frames] = (
                b"\x01" * copy_frames
            )

        coverage = sum(covered) / frame_count if frame_count else 0.0
        return bytes(output), coverage

    def save_ready_captures(self):
        """Save captures only after both streams have reached their end times."""
        if self.latest_timestamp_ns is None or self.latest_mic_end_ns is None:
            return

        waiting = []
        for capture in self.pending:
            imu_ready = self.latest_timestamp_ns >= capture["imu_end_ns"]
            mic_ready = self.latest_mic_end_ns >= capture["mic_end_ns"]
            if not (imu_ready and mic_ready):
                waiting.append(capture)
                continue

            motion_rows = [
                row for row in self.history
                if capture["imu_start_ns"] <= row[0] <= capture["imu_end_ns"]
            ]
            mic_pcm, mic_coverage = self.extract_microphone_window(
                self.mic_history,
                capture["mic_start_ns"],
                capture["mic_end_ns"],
            )

            try:
                recording_id, csv_path, wav_path = save_recording_pair(
                    capture["plot_type"],
                    capture["mode"],
                    motion_rows,
                    mic_pcm,
                )
                print(
                    f"Saved recording {recording_id:04d}: "
                    f"{len(motion_rows)} motion rows -> {csv_path}; "
                    f"{MIC_CAPTURE_AFTER_MS} ms microphone WAV -> {wav_path}; "
                    f"audio coverage={mic_coverage * 100:.1f}%"
                )
                if mic_coverage < 0.99:
                    print(
                        f"WARNING: microphone recording {recording_id:04d} "
                        f"contains zero-filled gaps ({(1.0 - mic_coverage) * 100:.1f}%)"
                    )
                send_response(capture["conn"], "SAMPLE_SAVED")
            except (OSError, ValueError, wave.Error) as error:
                print(f"Could not save recording pair: {error}")
                send_response(capture["conn"], "SAVE_FAILED")

        self.pending = waiting


# =============================================================================
# Detection and optional direction classification
# =============================================================================


def calculate_derivative(timestamp_ns, values, previous_timestamp_ns, previous_values):
    """Calculate dX/dt, dY/dt and dZ/dt from consecutive readings."""
    if previous_timestamp_ns is None or timestamp_ns <= previous_timestamp_ns:
        return (float("nan"),) * 3

    elapsed_seconds = (timestamp_ns - previous_timestamp_ns) / 1_000_000_000
    return tuple(
        (current - previous) / elapsed_seconds
        for current, previous in zip(values, previous_values)
    )


def threshold_detected(derivatives, sample_index):
    """Return True when any derivative axis exceeds the detection threshold."""
    return any(
        math.isfinite(axis[sample_index]) and abs(axis[sample_index]) > THRESHOLD
        for axis in derivatives
    )



# =============================================================================
# Live plotting
# =============================================================================


class LivePlot:
    """Display raw values, derivatives, or the FFT of the detection sensor."""

    def __init__(self):
        if PLOT_TYPE not in {"raw", "derivative", "fft"}:
            raise ValueError('PLOT_TYPE must be "raw", "derivative", or "fft"')
        if FFT_AREA_START_HZ < 0 or FFT_AREA_START_HZ >= FFT_MAX_FREQUENCY_HZ:
            raise ValueError("FFT_AREA_START_HZ must be between 0 and FFT_MAX_FREQUENCY_HZ")
        if FFT_TAP_AREA_SUM_THRESHOLD < 0.0:
            raise ValueError("FFT_TAP_AREA_SUM_THRESHOLD must be non-negative")
        if not 0.0 <= FFT_TAP_AREA_RATIO_THRESHOLD <= 100.0:
            raise ValueError("FFT_TAP_AREA_RATIO_THRESHOLD must be between 0 and 100")

        plt.ion()
        self.show_fft_metrics = (
            PLOT_TYPE == "fft" and PLOT_FFT_METRICS_OVER_TIME
        )
        subplot_count = 4 if self.show_fft_metrics else 3
        figure_size = (
            (PLOT_SIZE[0], PLOT_SIZE[1] + 2)
            if self.show_fft_metrics else PLOT_SIZE
        )
        self.figure, self.axes = plt.subplots(
            subplot_count, 1, sharex=False, figsize=figure_size
        )
        self.sensor_axes = self.axes[:3]
        self.metric_axis = self.axes[3] if self.show_fft_metrics else None

        plot_titles = {
            "raw": "raw values",
            "derivative": "derivative",
            "fft": "FFT magnitude",
        }
        self.figure.suptitle(
            f"Live {DETECTION_SENSOR} {plot_titles[PLOT_TYPE]} — mode: {MODE}"
        )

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
                area_label = axis.text(
                    0.98,
                    0.95,
                    "High-band area: waiting for data",
                    transform=axis.transAxes,
                    horizontalalignment="right",
                    verticalalignment="top",
                    fontsize=8,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                )
                self.fft_area_labels.append(area_label)

            axis.grid(True)

        self.combined_ratio_label = None
        if PLOT_TYPE == "fft":
            self.combined_ratio_label = self.axes[0].text(
                0.02,
                0.95,
                "Combined high-band ratio: waiting for data",
                transform=self.axes[0].transAxes,
                horizontalalignment="left",
                verticalalignment="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )

        if PLOT_TYPE == "fft":
            for axis in self.sensor_axes:
                axis.set_xlabel("Frequency (Hz)")
        else:
            self.sensor_axes[-1].set_xlabel("Time (s)")

        # Time-series buffers for the combined high-band area, total area,
        # and their ratio. These are populated once per FFT detection sample.
        self.metric_start_ns = None
        self.metric_times = []
        self.metric_high_areas = []
        self.metric_total_areas = []
        self.metric_ratios = []
        self.metric_high_line = None
        self.metric_total_line = None
        self.metric_ratio_line = None
        self.metric_ratio_axis = None
        self.metric_area_threshold_line = None
        self.metric_ratio_threshold_line = None

        if self.show_fft_metrics:
            self.metric_axis.set_title(
                "Combined X+Y+Z FFT areas and ratio over time"
            )
            self.metric_axis.set_ylabel("Area (amplitude × Hz)")
            self.metric_axis.set_xlabel("Time (s)")
            self.metric_axis.grid(True)
            self.metric_high_line = self.metric_axis.plot(
                [], [], label=f"High-band area (≥ {FFT_AREA_START_HZ:g} Hz)"
            )[0]
            self.metric_total_line = self.metric_axis.plot(
                [], [], label=f"Total area (0–{FFT_MAX_FREQUENCY_HZ:g} Hz)"
            )[0]
            self.metric_ratio_axis = self.metric_axis.twinx()
            self.metric_ratio_axis.set_ylabel("High-band / total (%)")
            self.metric_ratio_axis.set_ylim(0, 100)
            self.metric_ratio_line = self.metric_ratio_axis.plot(
                [], [], linestyle="--", label="Area ratio"
            )[0]
            self.metric_area_threshold_line = self.metric_axis.axhline(
                FFT_TAP_AREA_SUM_THRESHOLD,
                linestyle=":",
                label=f"High-band area threshold ({FFT_TAP_AREA_SUM_THRESHOLD:g})",
            )
            self.metric_ratio_threshold_line = self.metric_ratio_axis.axhline(
                FFT_TAP_AREA_RATIO_THRESHOLD,
                linestyle=":",
                label=f"Ratio threshold ({FFT_TAP_AREA_RATIO_THRESHOLD:g}%)",
            )

            metric_handles = [
                self.metric_high_line,
                self.metric_total_line,
                self.metric_ratio_line,
                self.metric_area_threshold_line,
                self.metric_ratio_threshold_line,
            ]
            self.metric_axis.legend(
                metric_handles,
                [line.get_label() for line in metric_handles],
                loc="upper left",
                fontsize=8,
            )

        self.times = []
        self.timestamps_ns = []
        self.values = [[], [], []]
        self.derivatives = [[], [], []]
        self.annotations = []
        self.window_start_ns = None

        self.figure.tight_layout()
        plt.show(block=False)

    def add_sample(self, timestamp_ns, values, derivatives):
        """Append one detection-sensor sample and maintain the plot buffer."""
        if self.window_start_ns is None:
            self.window_start_ns = timestamp_ns

        time_seconds = (timestamp_ns - self.window_start_ns) / 1_000_000_000

        if PLOT_TYPE == "fft":
            # Keep a rolling buffer for the FFT rather than resetting every
            # PLOT_WINDOW_SECONDS as the time-domain plots do.
            cutoff_ns = timestamp_ns - int(FFT_WINDOW_SECONDS * 1_000_000_000)
            while self.timestamps_ns and self.timestamps_ns[0] < cutoff_ns:
                self.timestamps_ns.pop(0)
                self.times.pop(0)
                for axis in range(3):
                    self.values[axis].pop(0)
                    self.derivatives[axis].pop(0)
        else:
            if time_seconds >= PLOT_WINDOW_SECONDS:
                self.clear_window()
                self.window_start_ns = timestamp_ns
                time_seconds = 0.0

        self.times.append(time_seconds)
        self.timestamps_ns.append(timestamp_ns)
        for axis in range(3):
            self.values[axis].append(values[axis])
            self.derivatives[axis].append(derivatives[axis])

    def clear_window(self):
        """Clear graph data and annotations without touching recording history."""
        self.times.clear()
        self.timestamps_ns.clear()
        for axis in range(3):
            self.values[axis].clear()
            self.derivatives[axis].clear()

        for annotation in self.annotations:
            annotation.remove()
        self.annotations.clear()

    def annotate_mode(self, sample_index, derivatives):
        """Label a detected tap with the configured recording mode."""
        if PLOT_TYPE != "derivative":
            return

        axis_index = max(
            range(3),
            key=lambda axis: abs(derivatives[axis][sample_index])
            if math.isfinite(derivatives[axis][sample_index]) else -1,
        )
        peak_value = derivatives[axis_index][sample_index]
        annotation = self.axes[axis_index].annotate(
            MODE,
            xy=(self.times[sample_index], peak_value),
            xytext=(6, 10),
            textcoords="offset points",
            arrowprops={"arrowstyle": "->"},
            fontsize=8,
        )
        self.annotations.append(annotation)

    def calculate_fft(self, axis_index):
        """Return a single-sided amplitude spectrum for one sensor axis.

        Android timestamps are used to estimate the sample rate. The data is
        interpolated onto a uniform time grid before applying the FFT, which
        makes the result more tolerant of small sensor-timing variations.
        """
        if len(self.timestamps_ns) < FFT_MIN_SAMPLES:
            return [], []

        timestamps = np.asarray(self.timestamps_ns, dtype=np.float64)
        signal = np.asarray(self.values[axis_index], dtype=np.float64)
        relative_seconds = (timestamps - timestamps[0]) / 1_000_000_000
        intervals = np.diff(relative_seconds)
        intervals = intervals[intervals > 0]

        if len(intervals) == 0:
            return [], []

        sample_rate = 1.0 / float(np.median(intervals))
        duration = float(relative_seconds[-1] - relative_seconds[0])
        sample_count = int(round(duration * sample_rate)) + 1
        if sample_count < FFT_MIN_SAMPLES:
            return [], []

        uniform_times = np.linspace(
            relative_seconds[0], relative_seconds[-1], sample_count
        )
        uniform_signal = np.interp(uniform_times, relative_seconds, signal)

        # Remove the DC component and reduce spectral leakage with a Hann window.
        uniform_signal -= np.mean(uniform_signal)
        window = np.hanning(sample_count)
        window_sum = float(np.sum(window))
        if window_sum == 0:
            return [], []

        spectrum = np.fft.rfft(uniform_signal * window)
        amplitude = np.abs(spectrum) / window_sum

        # Convert to a single-sided amplitude spectrum.
        if sample_count % 2 == 0:
            amplitude[1:-1] *= 2
        else:
            amplitude[1:] *= 2

        frequencies = np.fft.rfftfreq(sample_count, d=1.0 / sample_rate)
        return frequencies, amplitude

    @staticmethod
    def integrate_fft_area(frequencies, amplitude, lower_hz, upper_hz):
        """Integrate FFT magnitude between two frequencies using trapezoids."""
        if len(frequencies) < 2 or len(amplitude) != len(frequencies):
            return None

        lower_hz = max(float(lower_hz), float(frequencies[0]))
        upper_hz = min(float(upper_hz), float(frequencies[-1]))
        if lower_hz >= upper_hz:
            return None

        interior = (frequencies > lower_hz) & (frequencies < upper_hz)
        integration_frequencies = np.concatenate((
            np.array([lower_hz]),
            frequencies[interior],
            np.array([upper_hz]),
        ))
        integration_amplitude = np.interp(
            integration_frequencies, frequencies, amplitude
        )

        widths = np.diff(integration_frequencies)
        heights = (integration_amplitude[:-1] + integration_amplitude[1:]) / 2
        return float(np.sum(widths * heights))

    def calculate_fft_areas(self):
        """Return (high-band area, total area) for each of X, Y and Z.

        Both areas use the same upper frequency limit. The total area starts
        at 0 Hz; the high-band area starts at FFT_AREA_START_HZ.
        """
        areas = []
        for axis_index in range(3):
            frequencies, amplitude = self.calculate_fft(axis_index)
            if len(frequencies) < 2:
                return None

            upper_hz = min(
                float(FFT_MAX_FREQUENCY_HZ), float(frequencies[-1])
            )
            total_area = self.integrate_fft_area(
                frequencies, amplitude, 0.0, upper_hz
            )
            high_band_area = self.integrate_fft_area(
                frequencies, amplitude, FFT_AREA_START_HZ, upper_hz
            )
            if total_area is None or high_band_area is None:
                return None

            areas.append((high_band_area, total_area))

        return areas

    def add_fft_metrics(self, timestamp_ns, area_data):
        """Append combined FFT areas and ratio to the optional time plot."""
        if not self.show_fft_metrics or area_data is None:
            return

        high_band_sum = sum(item[0] for item in area_data)
        total_area_sum = sum(item[1] for item in area_data)
        if total_area_sum <= 0.0:
            ratio_percent = 0.0
        else:
            ratio_percent = 100.0 * high_band_sum / total_area_sum

        if self.metric_start_ns is None:
            self.metric_start_ns = timestamp_ns

        time_seconds = (timestamp_ns - self.metric_start_ns) / 1_000_000_000
        self.metric_times.append(time_seconds)
        self.metric_high_areas.append(high_band_sum)
        self.metric_total_areas.append(total_area_sum)
        self.metric_ratios.append(ratio_percent)

        # Keep only the most recent PLOT_WINDOW_SECONDS of metric history.
        cutoff_time = time_seconds - PLOT_WINDOW_SECONDS
        while self.metric_times and self.metric_times[0] < cutoff_time:
            self.metric_times.pop(0)
            self.metric_high_areas.pop(0)
            self.metric_total_areas.pop(0)
            self.metric_ratios.pop(0)

    def update(self):
        """Refresh the graph while keeping the configured axes fixed."""
        area_data = self.calculate_fft_areas() if PLOT_TYPE == "fft" else None

        for axis in range(3):
            if PLOT_TYPE == "fft":
                x_values, y_values = self.calculate_fft(axis)
                self.lines[axis].set_data(x_values, y_values)
                self.sensor_axes[axis].set_xlim(0, FFT_MAX_FREQUENCY_HZ)
                self.sensor_axes[axis].set_ylim(0, FFT_Y_LIMIT)

                if area_data is None:
                    self.fft_area_labels[axis].set_text(
                        "High-band / total area: insufficient data"
                    )
                else:
                    high_band_area, total_area = area_data[axis]
                    axis_ratio = (
                        100.0 * high_band_area / total_area
                        if total_area > 0.0 else None
                    )
                    ratio_text = (
                        f"Ratio: {axis_ratio:.1f}%"
                        if axis_ratio is not None else "Ratio: n/a"
                    )
                    label = (
                        f"Area > {FFT_AREA_START_HZ:g} Hz: {high_band_area:.4f}\n"
                        f"Total area (0–{FFT_MAX_FREQUENCY_HZ:g} Hz): {total_area:.4f}\n"
                        f"{ratio_text}"
                    )
                    self.fft_area_labels[axis].set_text(label)
            else:
                data = self.derivatives if PLOT_TYPE == "derivative" else self.values
                self.lines[axis].set_data(self.times, data[axis])
                self.sensor_axes[axis].set_xlim(0, PLOT_WINDOW_SECONDS)
                self.sensor_axes[axis].set_ylim(-PLOT_Y_LIMIT, PLOT_Y_LIMIT)

        if PLOT_TYPE == "fft" and self.combined_ratio_label is not None:
            if area_data is None:
                combined_label = "Combined high-band ratio: insufficient data"
            else:
                high_band_sum = sum(item[0] for item in area_data)
                total_area_sum = sum(item[1] for item in area_data)
                if total_area_sum > 0.0:
                    combined_ratio = 100.0 * high_band_sum / total_area_sum
                    combined_label = (
                        f"Combined high-band area: {high_band_sum:.4f} "
                        f"(threshold: {FFT_TAP_AREA_SUM_THRESHOLD:g})\n"
                        f"Combined ratio: {combined_ratio:.1f}% "
                        f"(threshold: {FFT_TAP_AREA_RATIO_THRESHOLD:.1f}%)"
                    )
                else:
                    combined_label = "Combined high-band ratio: n/a"
            self.combined_ratio_label.set_text(combined_label)

        if self.show_fft_metrics and self.metric_times:
            self.metric_high_line.set_data(
                self.metric_times, self.metric_high_areas
            )
            self.metric_total_line.set_data(
                self.metric_times, self.metric_total_areas
            )
            self.metric_ratio_line.set_data(
                self.metric_times, self.metric_ratios
            )

            latest_time = self.metric_times[-1]
            left_time = max(0.0, latest_time - PLOT_WINDOW_SECONDS)
            right_time = max(PLOT_WINDOW_SECONDS, latest_time)
            self.metric_axis.set_xlim(left_time, right_time)
            self.metric_ratio_axis.set_xlim(left_time, right_time)

            # Autoscale only the two area curves. The percentage axis stays
            # fixed at 0–100% for easy comparison with the detection threshold.
            self.metric_axis.relim()
            self.metric_axis.autoscale_view(scalex=False, scaley=True)
            self.metric_ratio_axis.set_ylim(0, 100)

        self.figure.canvas.draw_idle()


# =============================================================================
# Main processing loop
# =============================================================================


def process_sensor_sample(sample, conn, plot, recorder, detector_state):
    """Update the graph and run the detector selected by PLOT_TYPE."""
    timestamp_ns, sensor, x, y, z = sample

    # Recording always receives all sensors, not only the detection sensor.
    recorder.add_sample(sample)

    if sensor != DETECTION_SENSOR:
        return False

    values = (x, y, z)
    derivatives = calculate_derivative(
        timestamp_ns,
        values,
        detector_state["previous_timestamp_ns"],
        detector_state["previous_values"],
    )
    detector_state["previous_timestamp_ns"] = timestamp_ns
    detector_state["previous_values"] = values

    plot.add_sample(timestamp_ns, values, derivatives)

    if PLOT_TYPE == "fft":
        # FFT detection uses the combined high-band / total-area percentage.
        # Wait until at least FFT_MIN_SAMPLES have accumulated.
        if len(plot.timestamps_ns) < FFT_MIN_SAMPLES:
            return True

        area_data = plot.calculate_fft_areas()
        if area_data is None:
            return True

        # Store the same combined metrics used by the detector for the
        # optional fourth time-series subplot.
        plot.add_fft_metrics(timestamp_ns, area_data)

        # Both conditions must be satisfied for a tap:
        #   1. Combined high-band area exceeds its absolute threshold.
        #   2. Combined high-band / total-area ratio exceeds its percentage threshold.
        high_band_area_sum = sum(item[0] for item in area_data)
        total_area_sum = sum(item[1] for item in area_data)

        # A zero total area has no meaningful ratio and must not trigger.
        if total_area_sum <= 0.0:
            detector_state["fft_armed"] = True
            return True

        high_band_ratio_percent = (
            100.0 * high_band_area_sum / total_area_sum
        )

        area_condition = high_band_area_sum > FFT_TAP_AREA_SUM_THRESHOLD
        ratio_condition = (
            high_band_ratio_percent > FFT_TAP_AREA_RATIO_THRESHOLD
        )
        tap_condition = area_condition and ratio_condition

        if not tap_condition:
            # Rearm when either condition is no longer satisfied.
            detector_state["fft_armed"] = True
            return True

        if not detector_state["fft_armed"]:
            return True

        # One detection for each continuous interval where both conditions hold.
        detector_state["fft_armed"] = False
        detected_timestamp_ns = plot.timestamps_ns[-1]

    else:
        if len(plot.times) < 5:
            return True

        # Keep the original two-sample delay for derivative-based detection.
        center_index = len(plot.times) - 3

        if detector_state["cooldown"] > 0:
            detector_state["cooldown"] -= 1
            return True

        if not threshold_detected(plot.derivatives, center_index):
            return True

        detected_timestamp_ns = plot.timestamps_ns[center_index]

    recorder.start_capture(detected_timestamp_ns, conn)

    if PLOT_TYPE == "derivative":
        # The configured mode is the recording label; direction prediction is
        # not needed to save or label the detected tap.
        plot.annotate_mode(center_index, plot.derivatives)

    if PLOT_TYPE != "fft":
        detector_state["cooldown"] = COOLDOWN_SAMPLES

    return True


def main():
    events = queue.Queue()
    recorder = CaptureManager()
    plot = LivePlot()
    detector_state = {
        "previous_timestamp_ns": None,
        "previous_values": None,
        "cooldown": 0,
        "fft_armed": True,
    }

    receiver = threading.Thread(
        target=receive_connections,
        args=(events,),
        daemon=True,
        name="TCP-Receiver",
    )
    receiver.start()

    print(f"Detection sensor: {DETECTION_SENSOR}")
    print(f"Recording mode: {MODE}")
    motion_directory, mic_directory = recording_directories(PLOT_TYPE, MODE)
    print(f"Motion recordings: {motion_directory}")
    print(f"Microphone recordings: {mic_directory}")
    if PLOT_TYPE == "fft":
        print(
            "FFT tap conditions: "
            f"high-band area > {FFT_TAP_AREA_SUM_THRESHOLD:g} AND "
            f"high-band / total area ratio > {FFT_TAP_AREA_RATIO_THRESHOLD:.1f}% "
            f"(cutoff: {FFT_AREA_START_HZ:g} Hz, "
            f"range: 0–{FFT_MAX_FREQUENCY_HZ:g} Hz)"
        )

    while plt.fignum_exists(plot.figure.number):
        graph_changed = False

        while True:
            try:
                event = events.get_nowait()
            except queue.Empty:
                break

            if event[0] == "remove_last":
                handle_remove_command(event[1])
                continue

            if event[0] == "mic":
                _, _conn, mic_chunk = event
                recorder.add_mic_chunk(*mic_chunk)
                continue

            _, conn, sample = event
            graph_changed |= process_sensor_sample(
                sample, conn, plot, recorder, detector_state
            )

        if graph_changed:
            plot.update()

        plt.pause(PLOT_REFRESH_SECONDS)


if __name__ == "__main__":
    main()
