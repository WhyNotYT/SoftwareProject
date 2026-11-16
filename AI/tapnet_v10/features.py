"""Feature front-end for TapNet v10 (taps + rejects, IMU + microphone).

One code path for training *and* inference: everything is NumPy, so there is no torch/NumPy parity
to maintain.  A batch of 64 files costs a few milliseconds.

IMU branch — T_IMU = 10 frames of 10 ms (the 100 ms window every dump provides)
    jerk stack      24   d[n] = (r[n+1] - r[n]) * FS, signed, 4 samples x 6 channels
    complex STFT   144   16-sample (40 ms) frame ending at the frame end, mean removed, Hann,
                         rFFT bins 1..8 (25-200 Hz); per bin log1p(|X|/s), g*cos(phi), g*sin(phi)
                         with g = |X| / (|X| + eps)   (phase in a bounded, shift-safe form)

Microphone branch — T_MIC = 32 frames of 10 ms (320 ms)
    band log-power  32   16 log-spaced bands 200-7800 Hz, pre-emphasised, per-channel floor
                         normalised, log(P_b + eps) for L and R
    coherence       32   per band C_b = sum(L*conj(R)) / sqrt(P_L,b * P_R,b + eps) -> Re, Im
                         (shift invariant, bounded, carries the L-vs-R arrival-time cue)

D = 168 + 64 per pair of frames; the model runs one GRU per stream because the streams have
different lengths (100 ms vs 320 ms) — see `model.py`.
"""

from __future__ import annotations

import numpy as np

# Microphone normalisation: each channel of the window is divided by its own RMS over the whole
# window ("within the window"), which removes the microphone gain, the AGC and the per-channel gain
# mismatch between phones.  The value is stored in the exported model so a runtime can never apply a
# different normalisation than the one the model was trained with.
MIC_NORM = "window_rms"          # "window_rms" | "floor" (the previous 20th-percentile floor)
FLOOR_PERCENTILE = 20.0
FLOOR_MIN_COUNTS = 0.5          # 1 LSB: a digital-silence floor must not amplify the noise
WINDOW_RMS_MIN_COUNTS = 1.0     # 1 LSB: a silent window must stay silent, not be amplified
PREEMPHASIS = 0.97

# IMU STFT
IMU_FRAME = 4                   # grid samples per 10 ms frame at 400 Hz
IMU_STFT_N = 16                 # 40 ms analysis window
IMU_BINS = 8                    # bins 1..8 -> 25..200 Hz
IMU_EPS = 1e-6

# Mic STFT
MIC_HOP = 160                   # 10 ms at 16 kHz
MIC_NFFT = 256                  # 16 ms
MIC_BANDS = 16
MIC_FMIN = 200.0
MIC_FMAX = 7800.0
MIC_EPS = 1e-8


# ----------------------------------------------------------------------------- helpers
def _hann(n):
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def _band_edges(fmin, fmax, bands, nfft, rate):
    freqs = np.fft.rfftfreq(nfft, d=1.0 / rate)
    edges = np.logspace(np.log10(fmin), np.log10(fmax), bands + 1)
    index = np.searchsorted(freqs, edges)
    index = np.clip(index, 1, len(freqs) - 1)
    return index


IMU_WINDOW = _hann(IMU_STFT_N)
MIC_WINDOW = _hann(MIC_NFFT)
MIC_EDGES = _band_edges(MIC_FMIN, MIC_FMAX, MIC_BANDS, MIC_NFFT, 16000)


# ----------------------------------------------------------------------------- IMU
def imu_features(imu: np.ndarray) -> np.ndarray:
    """(B, IMU_N, 6) raw grid -> (B, 10, 168)."""
    imu = np.asarray(imu, np.float64)
    batch, samples, channels = imu.shape
    frames = (samples - 1) // IMU_FRAME
    out = np.zeros((batch, frames, channels * 4 + channels * IMU_BINS * 3), np.float64)

    # signed first difference (jerk), per 4-sample frame
    jerk = (imu[:, 1:] - imu[:, :-1]) * 400.0                     # (B, N-1, 6)
    jerk = jerk[:, :frames * IMU_FRAME].reshape(batch, frames, IMU_FRAME, channels)
    out[:, :, :channels * IMU_FRAME] = jerk.reshape(batch, frames, channels * IMU_FRAME)

    # per-frame complex spectrum of the 16 samples ending at the frame end
    pad = np.repeat(imu[:, :1], IMU_STFT_N, axis=1)               # edge hold for the first frames
    padded = np.concatenate([pad, imu], axis=1)                   # (B, N+16, 6)
    # frame f ends at grid sample (f+1)*IMU_FRAME -> padded index (f+1)*IMU_FRAME + IMU_STFT_N
    starts = (np.arange(frames) + 1) * IMU_FRAME + 1
    windowed = np.stack([padded[:, start:start + IMU_STFT_N] for start in starts], axis=1)
    windowed = windowed - windowed.mean(axis=2, keepdims=True)
    spectrum = np.fft.rfft(windowed * IMU_WINDOW[None, None, :, None], axis=2)
    magnitude = np.abs(spectrum[:, :, 1:IMU_BINS + 1, :])         # (B, T, 8, 6)
    phase = np.angle(spectrum[:, :, 1:IMU_BINS + 1, :])
    gate = magnitude / (magnitude + IMU_EPS)
    offset = channels * IMU_FRAME
    out[:, :, offset:offset + channels * IMU_BINS] = \
        np.log1p(magnitude).transpose(0, 1, 3, 2).reshape(batch, frames, channels * IMU_BINS)
    offset += channels * IMU_BINS
    out[:, :, offset:offset + channels * IMU_BINS] = \
        (gate * np.cos(phase)).transpose(0, 1, 3, 2).reshape(batch, frames, channels * IMU_BINS)
    offset += channels * IMU_BINS
    out[:, :, offset:offset + channels * IMU_BINS] = \
        (gate * np.sin(phase)).transpose(0, 1, 3, 2).reshape(batch, frames, channels * IMU_BINS)
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- microphone
def mic_features(mic: np.ndarray) -> np.ndarray:
    """(B, MIC_N, 2) raw counts -> (B, 32, 64)."""
    mic = np.asarray(mic, np.float64)
    batch = mic.shape[0]
    frames = (mic.shape[1] - MIC_NFFT) // MIC_HOP + 1

    # pre-emphasis ("derivative" of audio), then per-channel normalisation within the window
    emphasised = np.concatenate([mic[:, :1], mic[:, 1:] - PREEMPHASIS * mic[:, :-1]], axis=1)
    if MIC_NORM == "window_rms":
        level = np.sqrt(np.mean(emphasised ** 2, axis=1))                  # (B, 2)
        level = np.maximum(level, WINDOW_RMS_MIN_COUNTS)
    elif MIC_NORM == "floor":
        frame_len = MIC_HOP
        count = emphasised.shape[1] // frame_len
        frame_rms = np.sqrt(np.mean(
            emphasised[:, :count * frame_len].reshape(batch, count, frame_len, 2) ** 2, axis=2))
        level = np.maximum(np.percentile(frame_rms, FLOOR_PERCENTILE, axis=1), FLOOR_MIN_COUNTS)
    else:
        raise ValueError(f"unknown MIC_NORM {MIC_NORM!r}")
    normalised = emphasised / level[:, None, :]

    windowed = np.stack([normalised[:, start:start + MIC_NFFT]
                         for start in range(0, (frames - 1) * MIC_HOP + 1, MIC_HOP)], axis=1)
    spectrum = np.fft.rfft(windowed * MIC_WINDOW[None, None, :, None], axis=2)   # (B, T, F, 2)
    left = spectrum[:, :, :, 0]
    right = spectrum[:, :, :, 1]

    power_l = np.zeros((batch, frames, MIC_BANDS))
    power_r = np.zeros((batch, frames, MIC_BANDS))
    coherency = np.zeros((batch, frames, MIC_BANDS), np.complex128)
    for band in range(MIC_BANDS):
        lo, hi = MIC_EDGES[band], MIC_EDGES[band + 1]
        if hi <= lo:
            hi = lo + 1
        pl = np.sum(np.abs(left[:, :, lo:hi]) ** 2, axis=2)
        pr = np.sum(np.abs(right[:, :, lo:hi]) ** 2, axis=2)
        cross = np.sum(left[:, :, lo:hi] * np.conj(right[:, :, lo:hi]), axis=2)
        power_l[:, :, band] = pl
        power_r[:, :, band] = pr
        coherency[:, :, band] = cross / np.sqrt(pl * pr + MIC_EPS)

    out = np.zeros((batch, frames, MIC_BANDS * 4), np.float64)
    out[:, :, :MIC_BANDS] = np.log(power_l + MIC_EPS)
    out[:, :, MIC_BANDS:2 * MIC_BANDS] = np.log(power_r + MIC_EPS)
    out[:, :, 2 * MIC_BANDS:3 * MIC_BANDS] = np.real(coherency)
    out[:, :, 3 * MIC_BANDS:] = np.imag(coherency)
    return out.astype(np.float32)


def extract(imu: np.ndarray, mic: np.ndarray):
    return imu_features(imu), mic_features(mic)


IMU_DIM = 6 * IMU_FRAME + 6 * IMU_BINS * 3       # 168
MIC_DIM = MIC_BANDS * 4                          # 64
IMU_T = 10
MIC_T = 32
