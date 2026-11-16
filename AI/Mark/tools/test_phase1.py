#!/usr/bin/env python3
"""Phase-1 tests that need no phone (Plan_tapnet_v10_1.md §4).

Covers
    T3  fake_phone.py -> server (headless), slide: exactly one dump, mic coverage >= 99 %,
        dump spans onset-400 ms .. end+300 ms, sidecar fields filled
    T4  fake_phone.py -> server (headless), tap: IMU -400..+200 ms, mic -400..+400 ms
    T5  unit tests for the variable-window extractor (zero-fill gaps, overlapping chunks, chunk
        boundaries inside the window)
    T6  REMOVE_LAST removes CSV + WAV + sidecar together, IDs stay consistent
    T7  the original server is unchanged

T1 and T2 are produced by `calibrate_slide_detector.py` (legacy examples / tap dumps).

Usage
-----
    cd AI
    MPLBACKEND=Agg .venv/bin/python Mark/tools/test_phase1.py -v
    MPLBACKEND=Agg .venv/bin/python Mark/tools/test_phase1.py TestExtractor -v
"""

from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

MARK_DIR = Path(__file__).resolve().parent.parent
AI_DIR = MARK_DIR.parent
sys.path.insert(0, str(MARK_DIR))
sys.path.insert(0, str(MARK_DIR / "tools"))

import server_fft_microphone_stereo_slide as srv      # noqa: E402
from slide_detector import (                          # noqa: E402
    MIC_BYTES_PER_FRAME,
    MIC_SAMPLE_RATE_HZ,
    AudioFrameAssembler,
    FftTapParams,
    SlideDetectorParams,
    array_to_pcm16,
    replay_fft_tap_detector,
    replay_slide_detector,
)

FS = MIC_SAMPLE_RATE_HZ
IMU_RATE = 400.0


# ----------------------------------------------------------------------------- synthetic recordings
def make_slide_pair(directory: Path, duration=3.0, onset=1.0, burst=0.5,
                    noise_level=30, burst_level=9000):
    """A clean synthetic slide: quiet background, one 0.5 s 1-7.5 kHz burst at `onset`."""
    rng = np.random.default_rng(7)
    n = int(duration * FS)
    audio = rng.normal(0, noise_level, (n, 2))

    # band-limited burst: white noise through the same 1-7.5 kHz band the detector uses
    from scipy import signal as sps
    sos = sps.butter(4, [1000, 7500], btype="bandpass", fs=FS, output="sos")
    burst_n = int(burst * FS)
    band = sps.sosfilt(sos, rng.normal(0, burst_level, (burst_n, 2)), axis=0)
    start = int(onset * FS)
    audio[start:start + burst_n] += band

    return write_pair(directory, audio, duration, impulse_at=None)


def make_tap_pair(directory: Path, duration=2.0, onset=1.0, click_ms=20, impulse=45.0):
    """A synthetic tap: sharp accel impulse + a short broadband click."""
    rng = np.random.default_rng(11)
    n = int(duration * FS)
    audio = rng.normal(0, 30, (n, 2))
    click_n = int(click_ms / 1000 * FS)
    audio[int(onset * FS):int(onset * FS) + click_n] += rng.normal(0, 9000, (click_n, 2))
    return write_pair(directory, audio, duration, impulse_at=(onset, impulse))


def write_pair(directory: Path, audio: np.ndarray, duration: float, impulse_at=None):
    """Write `pair.csv` + `pair.wav` and return (csv_path, wav_path, first_t_ns)."""
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "pair.csv"
    wav_path = directory / "pair.wav"

    rng = np.random.default_rng(3)
    count = int(duration * IMU_RATE)
    t0 = 2_100_000_000_000_000
    interval_ns = int(round(1e9 / IMU_RATE))
    rows = []
    impulse_index = None
    if impulse_at is not None:
        impulse_index = int(impulse_at[0] * IMU_RATE)

    for index in range(count):
        t_ns = t0 + index * interval_ns
        accel = [rng.normal(0, 0.05), rng.normal(0, 0.05), 9.81 + rng.normal(0, 0.05)]
        if impulse_index is not None and 0 <= index - impulse_index < 3:
            # a short sharp impulse: alternating sign, high frequency content
            sign = 1.0 if (index - impulse_index) % 2 == 0 else -1.0
            accel[0] += sign * impulse_at[1]
            accel[1] += sign * impulse_at[1] * 0.8
        gyro = [rng.normal(0, 0.01) for _ in range(3)]
        rows.append([t_ns, "accel"] + accel)
        rows.append([t_ns, "gyro"] + gyro)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_ns", "sensor", "x", "y", "z"])
        writer.writerow([t0, "audio_start", FS, 2, 0])
        writer.writerows(rows)

    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(FS)
        handle.writeframes(array_to_pcm16(audio))
    return csv_path, wav_path, t0


# ----------------------------------------------------------------------------- server harness
def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_port(port, timeout=25.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


class ServerHarness:
    """Run the server headless on a free port with its own recordings dir."""

    def __init__(self, mode, recordings_dir, extra=()):
        self.mode = mode
        self.recordings_dir = Path(recordings_dir)
        self.port = free_port()
        self.extra = list(extra)
        self.process = None
        self.log_path = self.recordings_dir.parent / f"server_{mode}.log"

    def __enter__(self):
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR="/tmp/mpl")
        command = [sys.executable, str(MARK_DIR / "server_fft_microphone_stereo_slide.py"),
                   "--headless", "--port", str(self.port), "--recordings-dir",
                   str(self.recordings_dir), "--mode", self.mode, "--session", "test_session",
                   "--phone", "test_phone", "--operator", "unittest",
                   "--exit-after-saves", "1", "--quiet"] + self.extra
        self.log = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT,
                                        cwd=str(AI_DIR), env=env)
        if not wait_for_port(self.port):
            self.log.close()
            raise RuntimeError(f"server did not start; see {self.log_path}")
        return self

    def __exit__(self, *exc):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.log.close()
        return False

    def run_fake_phone(self, csv_path, wav_path, speed=10.0):
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR="/tmp/mpl")
        command = [sys.executable, str(MARK_DIR / "tools" / "fake_phone.py"),
                   "--csv", str(csv_path), "--wav", str(wav_path),
                   "--host", "127.0.0.1", "--port", str(self.port),
                   "--speed", str(speed), "--keep-open", "1.0"]
        return subprocess.run(command, capture_output=True, text=True, cwd=str(AI_DIR), env=env,
                              timeout=120)


def read_sidecar(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# ----------------------------------------------------------------------------- T5
class TestExtractor(unittest.TestCase):
    """T5: the variable-window microphone extractor."""

    @staticmethod
    def chunk(start_ns, samples):
        frames = int(samples.shape[0])
        return {"start_ns": start_ns, "end_ns": start_ns + frames * 1_000_000_000 // FS,
                "sample_rate": FS, "pcm": array_to_pcm16(samples)}

    def test_exact_copy(self):
        samples = np.arange(320, dtype=np.int16).reshape(160, 2)
        pcm, coverage = srv.extract_microphone_window([self.chunk(0, samples)], 0, 320_000_000 // 32)
        self.assertEqual(coverage, 1.0)
        np.testing.assert_array_equal(np.frombuffer(pcm, "<i2").reshape(-1, 2), samples)

    def test_gap_is_zero_filled_and_reported(self):
        left = np.full((80, 2), 100, np.int16)
        right = np.full((80, 2), 200, np.int16)
        # frames 0..79 present, 80..159 missing, 160..239 present
        chunks = [self.chunk(0, left), self.chunk(160 * 1_000_000_000 // FS, right)]
        pcm, coverage = srv.extract_microphone_window(chunks, 0, 240 * 1_000_000_000 // FS)
        data = np.frombuffer(pcm, "<i2").reshape(-1, 2)
        self.assertEqual(len(data), 240)
        np.testing.assert_array_equal(data[:80], 100)
        np.testing.assert_array_equal(data[80:160], 0)          # gap zero-filled
        np.testing.assert_array_equal(data[160:], 200)
        self.assertAlmostEqual(coverage, 160 / 240, places=6)

    def test_overlapping_chunks_later_wins(self):
        first = np.full((160, 2), 10, np.int16)
        second = np.full((160, 2), 20, np.int16)       # starts 80 frames later -> overlaps
        chunks = [self.chunk(0, first), self.chunk(80 * 1_000_000_000 // FS, second)]
        pcm, coverage = srv.extract_microphone_window(chunks, 0, 240 * 1_000_000_000 // FS)
        data = np.frombuffer(pcm, "<i2").reshape(-1, 2)
        self.assertEqual(coverage, 1.0)
        np.testing.assert_array_equal(data[:80], 10)
        np.testing.assert_array_equal(data[80:240], 20)

    def test_chunk_boundary_inside_window(self):
        # window starts 50 frames into the chunk
        samples = np.arange(400, dtype=np.int16).reshape(200, 2)
        pcm, coverage = srv.extract_microphone_window(
            [self.chunk(0, samples)], 50 * 1_000_000_000 // FS, 200 * 1_000_000_000 // FS)
        data = np.frombuffer(pcm, "<i2").reshape(-1, 2)
        self.assertEqual(len(data), 150)
        np.testing.assert_array_equal(data, samples[50:])
        self.assertEqual(coverage, 1.0)

    def test_chunk_extends_past_window_end(self):
        samples = np.arange(400, dtype=np.int16).reshape(200, 2)
        pcm, coverage = srv.extract_microphone_window(
            [self.chunk(0, samples)], 0, 100 * 1_000_000_000 // FS)
        data = np.frombuffer(pcm, "<i2").reshape(-1, 2)
        self.assertEqual(len(data), 100)
        np.testing.assert_array_equal(data, samples[:100])

    def test_empty_window(self):
        pcm, coverage = srv.extract_microphone_window([], 0, 0)
        self.assertEqual(pcm, b"")
        self.assertEqual(coverage, 0.0)


class TestFrameAssembler(unittest.TestCase):
    """Chunk boundaries that do not line up with 10 ms frames."""

    def test_odd_chunk_sizes_are_reassembled(self):
        assembler = AudioFrameAssembler(FS, 160, 2)
        rng = np.random.default_rng(0)
        total = np.zeros((0, 2), np.int16)
        frames = []
        start = 1_000_000_000
        position = 0
        for size in (37, 200, 13, 311, 999):
            block = rng.integers(-1000, 1000, (size, 2)).astype(np.int16)
            total = np.concatenate([total, block])
            t_ns = start + position * 1_000_000_000 // FS
            frames.extend(assembler.push(t_ns, array_to_pcm16(block)))
            position += size
        self.assertEqual(len(frames) * 160, (len(total) // 160) * 160)
        for index, (frame_ns, pcm) in enumerate(frames):
            expected_ns = start + index * 160 * 1_000_000_000 // FS
            self.assertEqual(frame_ns, expected_ns)
            np.testing.assert_array_equal(
                np.frombuffer(pcm, "<i2").reshape(-1, 2),
                total[index * 160:(index + 1) * 160])

    def test_gap_drops_partial_buffer(self):
        assembler = AudioFrameAssembler(FS, 160, 2)
        block = np.ones((100, 2), np.int16)
        self.assertEqual(assembler.push(0, array_to_pcm16(block)), [])
        # a chunk that is not contiguous restarts the buffer
        self.assertEqual(len(assembler.push(10_000_000_000, array_to_pcm16(block))), 0)
        self.assertEqual(len(assembler.push(10_000_000_000 + 60 * 1_000_000_000 // FS,
                                              array_to_pcm16(np.ones((100, 2), np.int16)))), 1)


# ----------------------------------------------------------------------------- detector behaviour
class TestSlideDetectorSynthetic(unittest.TestCase):
    """The state machine on a clean synthetic burst (also covers the tap/slide separation)."""

    def test_one_event_per_slide(self):
        with tempfile.TemporaryDirectory() as tmp:
            _csv, wav, _t0 = make_slide_pair(Path(tmp))
            from slide_detector import load_wav_stereo
            audio, rate = load_wav_stereo(wav)
            events, detector = replay_slide_detector(audio, rate, SlideDetectorParams(),
                                                     close_at_end=False)
            self.assertEqual(len(events), 1, msg=f"events={[(e.onset_ns/1e9, e.duration_s) for e in events]}")
            self.assertAlmostEqual(events[0].onset_ns / 1e9, 1.0, delta=0.05)
            self.assertGreater(events[0].duration_s, 0.35)
            self.assertLess(events[0].duration_s, 0.75)
            self.assertEqual(detector.rejected_long, 0)

    def test_silence_does_not_fire(self):
        audio = np.random.default_rng(1).normal(0, 30, (int(3.0 * FS), 2))
        events, _detector = replay_slide_detector(audio, FS, SlideDetectorParams())
        self.assertEqual(events, [])

    def test_click_is_rejected_short(self):
        audio = np.random.default_rng(1).normal(0, 30, (int(3.0 * FS), 2))
        start = int(1.0 * FS)
        audio[start:start + 320] += np.random.default_rng(2).normal(0, 9000, (320, 2))
        events, detector = replay_slide_detector(audio, FS, SlideDetectorParams())
        self.assertEqual(events, [])
        self.assertGreaterEqual(detector.rejected_short, 1)

    def test_long_noise_is_rejected_long(self):
        audio = np.random.default_rng(1).normal(0, 30, (int(6.0 * FS), 2))
        start = int(1.0 * FS)
        audio[start:start + int(4.0 * FS)] += np.random.default_rng(2).normal(0, 9000, (int(4.0 * FS), 2))
        events, detector = replay_slide_detector(audio, FS, SlideDetectorParams())
        self.assertEqual(events, [])
        self.assertGreaterEqual(detector.rejected_long, 1)


# ----------------------------------------------------------------------------- T6
class TestRemoveLast(unittest.TestCase):
    """T6: REMOVE_LAST removes the pair and its sidecar, and IDs stay consistent."""

    def test_save_and_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = srv.RECORDINGS_DIR
            srv.RECORDINGS_DIR = Path(tmp)
            try:
                rows = [(1, "accel", 0.0, 0.0, 9.8), (2, "gyro", 0.0, 0.0, 0.0)]
                pcm = array_to_pcm16(np.zeros((160, 2), np.int16))
                sidecar = {"schema_version": 1, "mode": "left"}
                first = srv.save_recording_pair("fft", "left", rows, pcm, sidecar)
                second = srv.save_recording_pair("fft", "left", rows, pcm, sidecar)
                self.assertEqual(first[0], 1)
                self.assertEqual(second[0], 2)
                for path in (second[1], second[2], second[3]):
                    self.assertTrue(Path(path).exists())

                removed = srv.remove_last_recording_pair("fft", "left")
                self.assertIsNotNone(removed)
                self.assertEqual(removed[0], 2)
                self.assertEqual(len(removed[1]), 3)                 # csv + json + wav
                for path in removed[1]:
                    self.assertFalse(Path(path).exists())
                self.assertTrue(Path(first[1]).exists())             # the older pair stays

                # the ID counter must not reuse 2 while 1 exists, and must be 2 again now
                third = srv.save_recording_pair("fft", "left", rows, pcm, sidecar)
                self.assertEqual(third[0], 2)

                # removing everything leaves no orphan sidecar behind
                srv.remove_last_recording_pair("fft", "left")
                srv.remove_last_recording_pair("fft", "left")
                motion_dir, mic_dir = srv.recording_directories("fft", "left")
                self.assertEqual(list(motion_dir.glob("*.csv")), [])
                self.assertEqual(list(motion_dir.glob("*.json")), [])
                self.assertEqual(list(mic_dir.glob("*.wav")), [])
                self.assertIsNone(srv.remove_last_recording_pair("fft", "left"))
            finally:
                srv.RECORDINGS_DIR = original


# ----------------------------------------------------------------------------- T3 / T4
class TestServerEndToEnd(unittest.TestCase):
    """T3 (slide) and T4 (tap) with fake_phone.py driving the headless server."""

    def _counts(self, recordings_dir, mode):
        motion = recordings_dir / "fft" / "motion_sensors" / mode
        mic = recordings_dir / "fft" / "mic" / mode
        return (sorted(motion.glob("*.csv")), sorted(motion.glob("*.json")),
                sorted(mic.glob("*.wav")))

    def test_slide_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recordings = tmp / "recordings"
            csv_path, wav_path, _t0 = make_slide_pair(tmp / "src")
            with ServerHarness("slide_left", recordings) as harness:
                result = harness.run_fake_phone(csv_path, wav_path, speed=10.0)
                harness.process.wait(timeout=60)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            csvs, jsons, wavs = self._counts(recordings, "slide_left")
            self.assertEqual(len(csvs), 1, msg=f"expected exactly one dump, got {len(csvs)}; "
                                               f"server log:\n{harness.log_path.read_text()}")
            self.assertEqual(len(wavs), 1)
            self.assertEqual(len(jsons), 1)

            with wave.open(str(wavs[0]), "rb") as handle:
                frames = handle.getnframes()
                rate = handle.getframerate()
            sidecar = read_sidecar(jsons[0])

            self.assertAlmostEqual(sidecar["mic_coverage"], 1.0, places=3)
            self.assertEqual(sidecar["session"], "test_session")
            self.assertEqual(sidecar["phone"], "test_phone")
            self.assertEqual(sidecar["mode"], "slide_left")
            self.assertEqual(sidecar["class"], "slide")
            self.assertEqual(sidecar["trigger"], "slide_audio")
            for key in ("t_detect_ns", "t_onset_ns", "t_end_ns", "imu_window_ns",
                        "mic_window_ns", "detector_params", "floors", "imu_corroboration"):
                self.assertIn(key, sidecar)
                self.assertIsNotNone(sidecar[key], msg=key)

            # the dump must span onset - 400 ms .. end + 300 ms
            mic_start, mic_end = sidecar["mic_window_ns"]
            imu_start, imu_end = sidecar["imu_window_ns"]
            self.assertEqual(mic_start, sidecar["t_onset_ns"] - 400_000_000)
            self.assertEqual(mic_end, sidecar["t_end_ns"] + 300_000_000)
            self.assertEqual(imu_start, mic_start)
            self.assertEqual(imu_end, mic_end)
            expected_frames = int(round((mic_end - mic_start) * rate / 1e9))
            self.assertLessEqual(abs(frames - expected_frames), 2)
            self.assertGreater((mic_end - mic_start) / 1e9, 1.0)   # a 0.5 s slide -> ~1.2 s

            # the CSV must cover the IMU window (fake_phone rebases the timeline, so compare spans)
            with csv_path.open() as handle:
                reader = csv.reader(handle)
                next(reader)
                times = [int(row[0]) for row in reader if len(row) > 1 and row[0].isdigit()]
            self.assertGreaterEqual(max(times) - min(times), imu_end - imu_start)

    def test_tap_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recordings = tmp / "recordings"
            csv_path, wav_path, _t0 = make_tap_pair(tmp / "src")

            # offline sanity: the synthetic impulse must fire the FFT tap detector exactly once
            rows, _audio_start = read_pair_csv(csv_path)
            accel_t = np.asarray([r[0] for r in rows if r[1] == "accel"], np.int64)
            accel_v = np.asarray([(r[2], r[3], r[4]) for r in rows if r[1] == "accel"], np.float64)
            hits = replay_fft_tap_detector(accel_t, accel_v, FftTapParams())
            self.assertGreaterEqual(len(hits), 1, "synthetic impulse does not trigger the FFT detector")

            with ServerHarness("right", recordings) as harness:
                result = harness.run_fake_phone(csv_path, wav_path, speed=10.0)
                harness.process.wait(timeout=60)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            csvs, jsons, wavs = self._counts(recordings, "right")
            self.assertGreaterEqual(len(csvs), 1)
            self.assertEqual(len(csvs), len(jsons))
            self.assertEqual(len(csvs), len(wavs))
            sidecar = read_sidecar(jsons[0])

            self.assertEqual(sidecar["mode"], "right")
            self.assertEqual(sidecar["class"], "right")
            self.assertEqual(sidecar["trigger"], "tap_fft")
            imu_start, imu_end = sidecar["imu_window_ns"]
            mic_start, mic_end = sidecar["mic_window_ns"]
            self.assertEqual(imu_end - imu_start, 600_000_000)     # -400..+200 ms
            self.assertEqual(mic_end - mic_start, 800_000_000)     # -400..+400 ms
            self.assertAlmostEqual(sidecar["mic_coverage"], 1.0, places=3)
            self.assertGreaterEqual(sidecar["imu_rate_hz"], 300.0)


class TestStreamMode(unittest.TestCase):
    """Stream mode writes continuous chunks of IMU + mic and never triggers."""

    def test_stream_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recordings = tmp / "recordings"
            csv_path, wav_path, _t0 = make_slide_pair(tmp / "src", duration=3.0)
            with ServerHarness("stream_idle_hand", recordings,
                               extra=["--stream-chunk-seconds", "1"]) as harness:
                result = harness.run_fake_phone(csv_path, wav_path, speed=10.0)
                harness.process.wait(timeout=60)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            motion = recordings / "fft" / "motion_sensors" / "stream_idle_hand"
            mic = recordings / "fft" / "mic" / "stream_idle_hand"
            csvs = sorted(motion.glob("*.csv"))
            wavs = sorted(mic.glob("*.wav"))
            jsons = sorted(motion.glob("*.json"))
            self.assertEqual(len(csvs), 1, msg=f"expected one 1 s stream chunk; "
                                               f"log:\n{harness.log_path.read_text()}")
            self.assertEqual(len(wavs), 1)
            self.assertEqual(len(jsons), 1)

            sidecar = read_sidecar(jsons[0])
            self.assertEqual(sidecar["class"], "stream")
            self.assertEqual(sidecar["trigger"], "stream")
            self.assertEqual(sidecar["mode"], "stream_idle_hand")
            self.assertAlmostEqual(sidecar["mic_coverage"], 1.0, places=2)
            start, end = sidecar["mic_window_ns"]
            self.assertEqual(end - start, 1_000_000_000)
            with wave.open(str(wavs[0]), "rb") as handle:
                self.assertEqual(handle.getnframes(), MIC_SAMPLE_RATE_HZ)   # exactly 1 s

            # a stream chunk must not create any tap/slide dump, and the incomplete tail is dropped
            self.assertEqual(list((recordings / "fft" / "motion_sensors").glob("*/slide_*")), [])


def read_pair_csv(csv_path):
    rows = []
    audio_start = None
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 2:
                continue
            if row[1] == "audio_start":
                audio_start = int(row[0])
                continue
            if row[1] not in ("accel", "gyro", "mag"):
                continue
            rows.append((int(row[0]), row[1], float(row[2]), float(row[3]), float(row[4])))
    return rows, audio_start


class TestLivePlot(unittest.TestCase):
    """The plotting code paths (Agg) — the GUI itself cannot run in this sandbox."""

    def test_update_paths(self):
        import matplotlib
        matplotlib.use("Agg")
        state = srv.RuntimeState()
        plot = srv.LivePlot(state)
        try:
            state.set_mode("slide_left")
            t = 0
            for index in range(40):
                t = 1_000_000_000 + index * 2_500_000
                plot.add_sample(t, (0.01, 0.02, 9.81), (0.0, 0.0, 0.0))
                pcm = array_to_pcm16(np.random.default_rng(index).normal(0, 40, (160, 2)))
                custom = array_to_pcm16(np.random.default_rng(index).normal(0, 40, (160, 2)))
                state.slide_detector.feed(t, custom)
                plot.add_mic_frame(state.slide_detector)
                plot.update()
            # and the tap-mode panels
            state.set_mode("right")
            areas = plot.calculate_fft_areas()
            self.assertIsNotNone(areas)
            plot.add_fft_metrics(t, areas)
            plot.update()
        finally:
            import matplotlib.pyplot as plt
            plt.close(plot.figure)


# ----------------------------------------------------------------------------- T7
class TestOriginalServerUntouched(unittest.TestCase):
    """T7: the original server keeps its original behaviour and does not use the new detector.

    `AI/Mark/` is not tracked by git, so a `git diff` check would pass vacuously.  Instead the
    original's own constants are asserted (the only field a user edits while recording is `MODE`,
    which is allowed) and the file is hashed for the hand-off message.
    """

    ORIGINAL = MARK_DIR / "server_fft_microphone_stereo.py"

    def test_original_keeps_its_behaviour(self):
        source = self.ORIGINAL.read_text(encoding="utf-8")
        # the original detector / window / history constants must still be there
        for marker in ("FFT_TAP_AREA_SUM_THRESHOLD = 15.0",
                       "FFT_TAP_AREA_RATIO_THRESHOLD = 15.0",
                       "CAPTURE_BEFORE_MS = 50",
                       "MIC_CAPTURE_AFTER_MS = 400",
                       "HISTORY_SECONDS = 1.0",
                       "def process_sensor_sample("):
            self.assertIn(marker, source, msg=f"original server lost: {marker}")
        # and it must not have been wired to the new Phase-1 code
        for forbidden in ("slide_detector", "SlideDetector", "server_fft_microphone_stereo_slide"):
            self.assertNotIn(forbidden, source,
                             msg=f"original server now references {forbidden}")

    def test_new_server_exists_separately(self):
        self.assertTrue((MARK_DIR / "server_fft_microphone_stereo_slide.py").is_file())
        self.assertTrue((MARK_DIR / "slide_detector.py").is_file())

    def test_report_hashes(self):
        import hashlib
        for name in ("server_fft_microphone_stereo.py", "server_fft_microphone_stereo_slide.py",
                     "slide_detector.py"):
            digest = hashlib.sha256((MARK_DIR / name).read_bytes()).hexdigest()[:16]
            print(f"  {name}: sha256 {digest}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
