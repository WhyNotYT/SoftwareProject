"""Microphone-led slide detector and audio front-end shared by the Phase-1 tools.

Imported (not re-implemented) by
    Mark/server_fft_microphone_stereo_slide.py   live server
    Mark/tools/calibrate_slide_detector.py       offline replay / tuning
    Mark/tools/fake_phone.py                     stream construction
    Mark/tools/test_phase1.py                    unit tests

It contains no matplotlib and no network code, so the tools can use it without a display.

Detector (see Plan_tapnet_v10_1.md §2.1)
----------------------------------------
Every 10 ms frame, per channel c in {L, R}:

    e_c = RMS of the 1.0-7.5 kHz band-passed signal (4th-order Butterworth, SOS, streaming)
    f_c = noise floor = 20th percentile of e_c over the last 5 s, excluding frames inside an event
    r   = max_c (e_c / f_c)                    # per-channel ratio cancels the L/R gain mismatch

state machine:

    IDLE    -> ACTIVE   when r > R_HI
    ACTIVE  -> ACTIVE   while r > R_LO (gaps shorter than HANG are bridged)
    ACTIVE  -> END      when r <= R_LO for HANG
    on END:  MIN_DUR <= duration <= MAX_DUR -> SLIDE event
             duration < MIN_DUR             -> rejected_short (taps, clicks, bumps)
             duration > MAX_DUR             -> rejected_long  (talking, music, fan)
    then LOCKOUT before IDLE may re-arm

The ratio of a frame is computed against the floor estimate that *precedes* it (causal), and
frames belonging to an ACTIVE event are marked so they never raise the floor they are compared to.
"""

from __future__ import annotations

import math
import wave
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from scipy import signal

# ----------------------------------------------------------------------------- defaults
MIC_SAMPLE_RATE_HZ = 16000
MIC_CHANNELS = 2
MIC_SAMPLE_WIDTH_BYTES = 2
MIC_BYTES_PER_FRAME = MIC_CHANNELS * MIC_SAMPLE_WIDTH_BYTES


@dataclass(frozen=True)
class SlideDetectorParams:
    """All slide-detector constants in one serialisable object (written into every sidecar)."""

    band_lo_hz: float = 1000.0
    band_hi_hz: float = 7500.0
    filter_order: int = 4
    frame_ms: float = 10.0
    r_hi: float = 3.0
    r_lo: float = 2.5
    hang_ms: float = 120.0
    min_dur_ms: float = 250.0
    max_dur_ms: float = 2500.0
    lockout_ms: float = 400.0
    floor_percentile: float = 20.0
    floor_seconds: float = 5.0
    min_background_frames: int = 50
    dead_frame_counts: float = 0.25      # frames quieter than this carry no noise-floor information
    candidate_ms: float = 100.0

    # -- derived
    @property
    def frame_s(self) -> float:
        return self.frame_ms / 1000.0

    def to_sidecar(self) -> dict:
        return asdict(self)


@dataclass
class SlideEvent:
    """One emitted slide, with everything the capture and the sidecar need."""

    onset_ns: int
    end_ns: int
    r_peak: float
    r_mean: float
    floor_l: float
    floor_r: float
    candidate_ns: Optional[int] = None
    truncated: bool = False          # stream ended while still ACTIVE (offline replay only)

    @property
    def duration_s(self) -> float:
        return (self.end_ns - self.onset_ns) / 1e9


# ----------------------------------------------------------------------------- audio plumbing
def pcm16_to_array(pcm: bytes, channels: int = MIC_CHANNELS) -> np.ndarray:
    """Little-endian int16 interleaved PCM -> (samples, channels) float64."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    if channels > 1:
        x = x.reshape(-1, channels)
    else:
        x = x.reshape(-1, 1)
    return x


def array_to_pcm16(x: np.ndarray) -> bytes:
    return np.clip(np.rint(x), -32768, 32767).astype("<i2").tobytes()


def load_wav_stereo(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV as (samples, channels) int16, keeping the native rate."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        rate = wav.getframerate()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    return pcm16_to_array(raw, channels), rate


def resample_to_16k(x: np.ndarray, rate: int, target: int = MIC_SAMPLE_RATE_HZ) -> np.ndarray:
    """Anti-aliased polyphase resample (192 kHz -> 16 kHz is a factor-12 decimation)."""
    x = np.asarray(x, dtype=np.float64)
    if rate == target:
        return x
    divisor = math.gcd(int(rate), int(target))
    up = target // divisor
    down = rate // divisor
    return signal.resample_poly(x, up, down, axis=0)


class AudioFrameAssembler:
    """Turn variable-size microphone chunks into fixed-size frames with start timestamps.

    The phone may send any chunk size and chunk boundaries may fall anywhere, so partial frames are
    carried over.  If a chunk does not continue the accumulated buffer (a gap or an out-of-order
    chunk), the partial buffer is dropped instead of gluing unrelated audio together.
    """

    def __init__(self, sample_rate: int = MIC_SAMPLE_RATE_HZ, frame_samples: int = 160,
                 channels: int = MIC_CHANNELS):
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.channels = channels
        self.frame_bytes = frame_samples * channels * MIC_SAMPLE_WIDTH_BYTES
        self.frame_ns = int(round(frame_samples * 1e9 / sample_rate))
        self._buffer = bytearray()
        self._buffer_start_ns: Optional[int] = None
        self.dropped_ns = 0

    def reset(self) -> None:
        self._buffer.clear()
        self._buffer_start_ns = None

    def _expected_start_ns(self) -> Optional[int]:
        if self._buffer_start_ns is None:
            return None
        missing_frames = len(self._buffer) / (self.channels * MIC_SAMPLE_WIDTH_BYTES)
        return self._buffer_start_ns + int(round(missing_frames * 1e9 / self.sample_rate))

    def push(self, start_ns: int, pcm: bytes) -> list[tuple[int, bytes]]:
        frames: list[tuple[int, bytes]] = []
        if not pcm:
            return frames
        expected = self._expected_start_ns()
        if expected is not None:
            tolerance = max(self.frame_ns // 2, 1_000_000)
            if abs(start_ns - expected) > tolerance:
                self.dropped_ns += len(self._buffer) // (self.channels * MIC_SAMPLE_WIDTH_BYTES) \
                    * 1_000_000_000 // self.sample_rate
                self._buffer.clear()
                self._buffer_start_ns = None
        if self._buffer_start_ns is None:
            self._buffer_start_ns = start_ns

        self._buffer.extend(pcm)
        while len(self._buffer) >= self.frame_bytes:
            frames.append((self._buffer_start_ns, bytes(self._buffer[:self.frame_bytes])))
            del self._buffer[:self.frame_bytes]
            self._buffer_start_ns += self.frame_ns
        return frames


class MicBandFrontEnd:
    """Streaming 1.0-7.5 kHz band-pass and per-frame RMS, one filter state per channel."""

    def __init__(self, params: SlideDetectorParams = SlideDetectorParams(),
                 sample_rate: int = MIC_SAMPLE_RATE_HZ, channels: int = MIC_CHANNELS):
        self.params = params
        self.sample_rate = sample_rate
        self.channels = channels
        nyquist = sample_rate / 2.0
        high = min(params.band_hi_hz, nyquist * 0.98)
        low = max(params.band_lo_hz, 1.0)
        if not 0.0 < low < high < nyquist:
            raise ValueError(f"band {low}-{high} Hz is not inside 0-{nyquist} Hz")
        self.sos = signal.butter(params.filter_order, [low, high], btype="bandpass",
                                 fs=sample_rate, output="sos")
        self._zi = np.zeros((self.sos.shape[0], 2, channels), dtype=np.float64)

    def reset(self) -> None:
        self._zi = np.zeros_like(self._zi)

    def process(self, pcm: bytes) -> np.ndarray:
        """Return the band RMS of this frame per channel, shape (channels,)."""
        x = pcm16_to_array(pcm, self.channels)
        if len(x) == 0:
            return np.zeros(self.channels)
        y, self._zi = signal.sosfilt(self.sos, x, axis=0, zi=self._zi)
        return np.sqrt(np.mean(y * y, axis=0))


def batch_band_energy(x: np.ndarray, sample_rate: int, params: SlideDetectorParams) -> np.ndarray:
    """Offline twin of MicBandFrontEnd over a whole recording -> (frames, channels)."""
    sos = signal.butter(params.filter_order, [params.band_lo_hz, params.band_hi_hz],
                        btype="bandpass", fs=sample_rate, output="sos")
    y = signal.sosfilt(sos, x, axis=0)
    frame = int(round(sample_rate * params.frame_s))
    count = len(y) // frame
    if count == 0:
        return np.zeros((0, x.shape[1]))
    return np.sqrt(np.mean(y[:count * frame].reshape(count, frame, x.shape[1]) ** 2, axis=1))


class NoiseFloorTracker:
    """20th percentile of recent frame energy, per channel, excluding frames inside an event."""

    def __init__(self, params: SlideDetectorParams = SlideDetectorParams(),
                 channels: int = MIC_CHANNELS, sample_rate: int = MIC_SAMPLE_RATE_HZ):
        self.params = params
        self.channels = channels
        maxlen = max(1, int(round(params.floor_seconds / params.frame_s)))
        self._history: deque[tuple[np.ndarray, bool]] = deque(maxlen=maxlen)
        self._floor = np.full(channels, 1e-9)

    def reset(self) -> None:
        self._history.clear()
        self._floor = np.full(self.channels, 1e-9)

    def update(self, energy: np.ndarray, in_event: bool) -> np.ndarray:
        """Record one frame and return the floor that frames *after* it will be compared to.

        * frames at digital zero are not recorded (they carry no information about the room),
        * the floor is recomputed only when enough non-event frames are available; otherwise the
          last good value is held, so a long event cannot drag its own reference floor with it.
        """
        energy = np.asarray(energy, dtype=np.float64)
        if float(np.max(energy)) < self.params.dead_frame_counts:
            return self._floor
        background = [value for value, inside in self._history if not inside]
        if len(background) >= self.params.min_background_frames:
            self._floor = np.maximum(
                np.percentile(np.asarray(background), self.params.floor_percentile, axis=0), 1e-9)
        self._history.append((energy, in_event))
        return self._floor

    @property
    def has_history(self) -> bool:
        return len(self._history) > 0

    @property
    def background_count(self) -> int:
        """Number of frames in the window that are not part of an event."""
        return sum(1 for _value, inside in self._history if not inside)

    @property
    def floor(self) -> np.ndarray:
        background = np.asarray([value for value, inside in self._history if not inside], np.float64)
        if len(background) < 1:
            return np.full(self.channels, 1e-9)
        return np.maximum(np.percentile(background, self.params.floor_percentile, axis=0), 1e-9)


# ----------------------------------------------------------------------------- detector
class SlideDetector:
    """Microphone-led slide detector: onset, duration and end of a slide event."""

    def __init__(self, params: SlideDetectorParams = SlideDetectorParams(),
                 sample_rate: int = MIC_SAMPLE_RATE_HZ, channels: int = MIC_CHANNELS):
        self.params = params
        self.sample_rate = sample_rate
        self.channels = channels
        frame_samples = int(round(sample_rate * params.frame_s))
        self.assembler = AudioFrameAssembler(sample_rate, frame_samples, channels)
        self.front = MicBandFrontEnd(params, sample_rate, channels)
        self.floor = NoiseFloorTracker(params, channels, sample_rate)
        self.enabled = True
        self.reset_state(keep_floor=False)

    # -- state
    def reset_state(self, keep_floor: bool = True) -> None:
        self.state = "IDLE"
        self.onset_ns: Optional[int] = None
        self.last_on_ns: Optional[int] = None
        self._lockout_until_ns = -1
        self._r_peak = 0.0
        self._r_sum = 0.0
        self._r_count = 0
        self._floor_at_onset = np.full(self.channels, 1e-9)
        self.candidate_ns: Optional[int] = None
        self.last_r = 0.0
        self.last_floor = np.full(self.channels, 1e-9)
        self.last_frame_ns: Optional[int] = None
        self.rejected_short = 0
        self.rejected_long = 0
        self.accepted = 0
        self.trace: deque[tuple[int, float]] = deque(maxlen=2000)   # (t_ns, r) for the live view
        if not keep_floor:
            self.floor.reset()

    def reset(self) -> None:
        self.assembler.reset()
        self.front.reset()
        self.floor.reset()
        self.reset_state(keep_floor=False)

    # -- feeding
    def feed(self, start_ns: int, pcm: bytes) -> list[SlideEvent]:
        """Push one microphone chunk; returns the slide events that ended inside it."""
        out: list[SlideEvent] = []
        for frame_ns, frame_pcm in self.assembler.push(start_ns, pcm):
            energy = self.front.process(frame_pcm)
            event = self.push_frame(frame_ns, energy)
            if event is not None:
                out.append(event)
        return out

    def push_frame(self, t_ns: int, energy: np.ndarray) -> Optional[SlideEvent]:
        p = self.params
        floor = self.floor.update(energy, self.state == "ACTIVE")
        self.last_floor = floor
        ratio = float(np.max(np.asarray(energy) / floor)) if self.enabled else 0.0
        self.last_r = ratio
        self.last_frame_ns = t_ns
        self.trace.append((t_ns, ratio))

        if not self.enabled:
            self.state = "DISABLED"
            return None
        # Warm-up gate: until the floor tracker holds a real background window, a ratio of
        # "energy / almost-zero floor" is meaningless and would fire on the first frames of every
        # connection (and on the first frames after a reset).  Nothing may leave IDLE before this.
        if self.floor.background_count < p.min_background_frames:
            self.state = "WARMUP"
            return None
        if self.state in ("WARMUP", "DISABLED"):
            self.state = "IDLE"
        if self.state == "LOCKOUT" and t_ns >= self._lockout_until_ns:
            self.state = "IDLE"

        event = None
        if self.state == "IDLE":
            if ratio > p.r_hi:
                self.state = "ACTIVE"
                self.onset_ns = t_ns
                self.last_on_ns = t_ns
                self._floor_at_onset = floor.copy()
                self._r_peak = ratio
                self._r_sum = ratio
                self._r_count = 1
                self.candidate_ns = None
            return None

        if self.state == "ACTIVE":
            self._r_peak = max(self._r_peak, ratio)
            self._r_sum += ratio
            self._r_count += 1
            if self.candidate_ns is None and (t_ns - self.onset_ns) >= p.candidate_ms * 1e6:
                self.candidate_ns = t_ns
            if ratio > p.r_lo:
                self.last_on_ns = t_ns
                return None
            if (t_ns - self.last_on_ns) < p.hang_ms * 1e6:
                return None
            event = self._close_event(t_ns)
            self.state = "LOCKOUT"
            self._lockout_until_ns = t_ns + int(p.lockout_ms * 1e6)
            return event
        return None

    def _close_event(self, t_ns: int, truncated: bool = False) -> Optional[SlideEvent]:
        p = self.params
        onset = int(self.onset_ns)
        end = int(self.last_on_ns) + int(round(p.frame_s * 1e9))
        duration_ms = (end - onset) / 1e6
        if duration_ms < p.min_dur_ms:
            self.rejected_short += 1
            return None
        if duration_ms > p.max_dur_ms:
            self.rejected_long += 1
            return None
        self.accepted += 1
        return SlideEvent(onset_ns=onset, end_ns=end, r_peak=self._r_peak,
                          r_mean=(self._r_sum / max(self._r_count, 1)),
                          floor_l=float(self._floor_at_onset[0]),
                          floor_r=float(self._floor_at_onset[-1]),
                          candidate_ns=self.candidate_ns, truncated=truncated)

    def finish(self) -> Optional[SlideEvent]:
        """Offline only: close an event that is still ACTIVE when the recording ends."""
        if self.state == "ACTIVE" and self.last_on_ns is not None:
            event = self._close_event(self.last_on_ns, truncated=True)
            self.state = "IDLE"
            return event
        return None


# ----------------------------------------------------------------------------- offline replay
def replay_slide_detector(x: np.ndarray, sample_rate: int,
                          params: SlideDetectorParams = SlideDetectorParams(),
                          chunk_ms: float = 100.0,
                          close_at_end: bool = True) -> tuple[list[SlideEvent], SlideDetector]:
    """Run the exact server detector over a whole recording, chunk by chunk.

    Returns (events, detector) so callers can read the rejection counters and the ratio trace.
    """
    detector = SlideDetector(params, sample_rate)
    x = np.asarray(x, dtype=np.float64)
    chunk = max(1, int(round(sample_rate * chunk_ms / 1000.0)))
    events: list[SlideEvent] = []
    for start in range(0, len(x), chunk):
        pcm = array_to_pcm16(x[start:start + chunk])
        start_ns = int(round(start * 1e9 / sample_rate))
        events.extend(detector.feed(start_ns, pcm))
    if close_at_end:
        tail = detector.finish()
        if tail is not None:
            events.append(tail)
    return events, detector


# ----------------------------------------------------------------------------- FFT tap detector
def compute_fft_spectrum(timestamps_ns: Iterable[int], values: Iterable[float],
                         min_samples: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum exactly as the server's live FFT view computes it."""
    timestamps = np.asarray(list(timestamps_ns), dtype=np.float64)
    values = np.asarray(list(values), dtype=np.float64)
    if len(timestamps) < min_samples:
        return np.zeros(0), np.zeros(0)

    relative = (timestamps - timestamps[0]) / 1e9
    intervals = np.diff(relative)
    intervals = intervals[intervals > 0]
    if len(intervals) == 0:
        return np.zeros(0), np.zeros(0)

    sample_rate = 1.0 / float(np.median(intervals))
    count = int(round((relative[-1] - relative[0]) * sample_rate)) + 1
    if count < min_samples:
        return np.zeros(0), np.zeros(0)

    uniform_t = np.linspace(relative[0], relative[-1], count)
    uniform = np.interp(uniform_t, relative, values)
    uniform -= np.mean(uniform)
    window = np.hanning(count)
    window_sum = float(np.sum(window))
    if window_sum == 0.0:
        return np.zeros(0), np.zeros(0)

    spectrum = np.fft.rfft(uniform * window)
    amplitude = np.abs(spectrum) / window_sum
    if count % 2 == 0:
        amplitude[1:-1] *= 2.0
    else:
        amplitude[1:] *= 2.0
    return np.fft.rfftfreq(count, d=1.0 / sample_rate), amplitude


def integrate_area(frequencies: np.ndarray, amplitude: np.ndarray,
                   lower_hz: float, upper_hz: float) -> Optional[float]:
    """Trapezoid integral of the amplitude spectrum between two frequencies."""
    if len(frequencies) < 2 or len(amplitude) != len(frequencies):
        return None
    lower_hz = max(float(lower_hz), float(frequencies[0]))
    upper_hz = min(float(upper_hz), float(frequencies[-1]))
    if lower_hz >= upper_hz:
        return None
    interior = (frequencies > lower_hz) & (frequencies < upper_hz)
    f = np.concatenate(([lower_hz], frequencies[interior], [upper_hz]))
    a = np.interp(f, frequencies, amplitude)
    return float(np.sum(np.diff(f) * (a[:-1] + a[1:]) / 2.0))


@dataclass(frozen=True)
class FftTapParams:
    """The original server's FFT tap detector constants."""

    window_seconds: float = 0.1
    max_frequency_hz: float = 200.0
    min_samples: int = 8
    area_start_hz: float = 50.0
    area_sum_threshold: float = 15.0
    area_ratio_threshold_percent: float = 15.0

    def to_sidecar(self) -> dict:
        return asdict(self)


def fft_tap_areas(timestamps_ns, values_x, values_y, values_z,
                  params: FftTapParams = FftTapParams()) -> Optional[list[tuple[float, float]]]:
    """(high-band area, total area) per axis, or None when there is not enough data."""
    areas = []
    for values in (values_x, values_y, values_z):
        frequencies, amplitude = compute_fft_spectrum(timestamps_ns, values, params.min_samples)
        if len(frequencies) < 2:
            return None
        upper = min(params.max_frequency_hz, float(frequencies[-1]))
        total = integrate_area(frequencies, amplitude, 0.0, upper)
        high = integrate_area(frequencies, amplitude, params.area_start_hz, upper)
        if total is None or high is None:
            return None
        areas.append((high, total))
    return areas


class FftTapDetector:
    """The original server's FFT tap trigger, as an importable state machine.

    Fires once per continuous interval where both the high-band area and the high-band ratio
    exceed their thresholds, then re-arms when either condition stops holding.
    """

    def __init__(self, params: FftTapParams = FftTapParams()):
        self.params = params
        self.armed = True
        self.last_metrics: Optional[tuple[float, float, float]] = None   # (high sum, total sum, ratio %)

    def reset(self) -> None:
        self.armed = True
        self.last_metrics = None

    def push(self, areas: Optional[list[tuple[float, float]]]) -> bool:
        if areas is None:
            return False
        high_sum = sum(item[0] for item in areas)
        total_sum = sum(item[1] for item in areas)
        if total_sum <= 0.0:
            self.last_metrics = (high_sum, total_sum, 0.0)
            self.armed = True
            return False
        ratio = 100.0 * high_sum / total_sum
        self.last_metrics = (high_sum, total_sum, ratio)
        condition = (high_sum > self.params.area_sum_threshold
                     and ratio > self.params.area_ratio_threshold_percent)
        if not condition:
            self.armed = True
            return False
        if not self.armed:
            return False
        self.armed = False
        return True


def replay_fft_tap_detector(timestamps_ns, values: np.ndarray,
                            params: FftTapParams = FftTapParams()) -> list[int]:
    """Run the original FFT tap detector over a recording; returns detected timestamps (ns)."""
    timestamps = np.asarray(list(timestamps_ns), dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    window_ns = int(params.window_seconds * 1e9)
    detector = FftTapDetector(params)
    detections: list[int] = []
    for index in range(len(timestamps)):
        cutoff = timestamps[index] - window_ns
        first = int(np.searchsorted(timestamps, cutoff, side="left"))
        if index - first + 1 < params.min_samples:
            continue
        areas = fft_tap_areas(timestamps[first:index + 1],
                              values[first:index + 1, 0],
                              values[first:index + 1, 1],
                              values[first:index + 1, 2], params)
        if detector.push(areas):
            detections.append(int(timestamps[index]))
    return detections
