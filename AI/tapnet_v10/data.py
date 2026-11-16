"""TapNet v10 (taps + rejects, IMU + microphone) — data pipeline.

Recording layout produced by the Mark server:

    <root>/fft/motion_sensors/<mode>/NNNN.csv
    <root>/fft/mic/<mode>/NNNN.wav
    <root>/fft/motion_sensors/<mode>/NNNN.json      (only for the newest dumps)

Two formats exist and both are handled:

| recorded by | IMU window | mic window | sidecar |
|---|---|---|---|
| old server | trigger -50 … +50 ms | trigger 0 … +400 ms | no |
| new server | trigger -400 … +200 ms | trigger -400 … +400 ms | yes |

**Anchor.** The window is anchored on the IMU *jerk peak* (`t_imp`), not on the trigger: the FFT
trigger fires after its 0.1 s window fills, so the impact is 5–37 ms earlier in the old dumps and
up to 266 ms earlier in the new ones. Every dump contains exactly one event, so the strongest jerk
in the dump is the impact.

**Window (identical for training and for the live server).**

    IMU : t_imp - 50 … +50 ms on a 400 Hz grid (41 samples, zero-order hold)
    mic : t_imp + 0 … +330 ms at 16 kHz (5280 samples)

Where a dump does not reach far enough, the edge sample is held (the same zero-order-hold the
runtime uses when its ring buffer is short).

Classes: `none, left, right, up, down, front`.  `top→up`, `bottom→down`, and every `*_reject`
folder (`back_reject`, `move_reject`, `change_hand_reject`, …) is the `none` class.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

G = 9.80665
FS = 400                       # IMU grid rate (Hz)
IMU_PRE_MS = 50.0              # IMU window starts this long before the impact
IMU_POST_MS = 50.0             # ... and ends this long after it
MIC_POST_MS = 330.0            # mic window runs from the impact for this long
MIC_RATE = 16000

CLASSES = ["none", "left", "right", "up", "down", "front"]
TAP0 = 1                       # indices >= TAP0 are accepted taps, index 0 is `none`
MODE_MAP = {"top": "up", "bottom": "down"}

IMU_N = int(round((IMU_PRE_MS + IMU_POST_MS) / 1000.0 * FS)) + 1     # 41 samples
MIC_N = int(round(MIC_POST_MS / 1000.0 * MIC_RATE))                  # 5280 samples
ANCHOR_SEARCH_MS = 300.0       # how far before the trigger the impact may be

SIDECAR_ONLY_KEYS = ("t_detect_ns", "imu_window_ns", "mic_window_ns")


# ----------------------------------------------------------------------------- loading
@dataclass
class Pair:
    csv_path: str
    wav_path: str
    json_path: str | None
    root: str                  # "recordings" / "recordings2" (the device/session group)
    mode: str
    cls: str
    y: int
    t_imp_ns: int              # anchor: IMU jerk peak
    t_trig_ns: int             # the server's trigger time
    imu_n: int

    @property
    def name(self) -> str:
        return f"{self.root}/{self.mode}/{Path(self.csv_path).stem}"


def _read_csv(path):
    t, a, g, m = [], [], [], []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 5 or row[0] == "t_ns":
                continue
            sensor = row[1]
            try:
                ts = int(row[0])
                x, y, z = float(row[2]), float(row[3]), float(row[4])
            except ValueError:
                continue
            if sensor == "accel":
                t.append(ts); a.append((x, y, z))
            elif sensor == "gyro":
                g.append((x, y, z))
            elif sensor == "mag":
                m.append((ts, x, y, z))
    return (np.asarray(t, np.int64), np.asarray(a, np.float64),
            np.asarray(g, np.float64), np.asarray(m, np.float64))


def _read_wav(path):
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, channels)
    if channels == 1:
        x = np.repeat(x, 2, axis=1)
    return x[:, :2], rate


def jerk_peak_time(accel_t, accel_g):
    """Time of the strongest |d accel / dt| sample (the impact) and its magnitude."""
    if len(accel_t) < 5:
        return int(accel_t[-1]) if len(accel_t) else 0, 0.0
    dt = np.diff(accel_t) / 1e9
    valid = dt > 0
    if valid.sum() < 3:
        return int(accel_t[-1]), 0.0
    derivative = np.diff(accel_g, axis=0)[valid] / dt[valid][:, None]
    magnitude = np.linalg.norm(derivative, axis=1)
    index = int(np.argmax(magnitude))
    return int(accel_t[1:][valid][index]), float(magnitude[index])


def mode_class(mode):
    mode = MODE_MAP.get(mode, mode)
    if mode in CLASSES[1:]:
        return mode
    if mode.endswith("_reject") or mode.startswith("reject_"):
        return "none"
    if mode == "none":
        return "none"
    return None


def scan(roots, verbose=True):
    """Find every CSV/WAV pair under the given recording roots."""
    pairs, dropped = [], []
    seen = set()
    for root_dir in roots:
        root = Path(root_dir)
        if not root.is_dir():
            dropped.append((str(root), "root missing"))
            continue
        root_name = root.name
        motion_root = root / "fft" / "motion_sensors"
        for mode_dir in sorted(p for p in motion_root.glob("*") if p.is_dir()):
            mode = mode_dir.name
            cls = mode_class(mode)
            if cls is None:
                dropped.append((str(mode_dir), f"unknown mode '{mode}'"))
                continue
            for csv_path in sorted(mode_dir.glob("*.csv")):
                wav_path = root / "fft" / "mic" / mode / f"{csv_path.stem}.wav"
                if not wav_path.is_file():
                    dropped.append((str(csv_path), "missing WAV"))
                    continue
                sidecar = csv_path.with_suffix(".json")
                sidecar = sidecar if sidecar.is_file() else None
                t, accel, gyro, mag = _read_csv(csv_path)
                if len(t) < 8 or len(accel) < 8:
                    dropped.append((str(csv_path), "too few IMU rows"))
                    continue
                digest = hashlib.md5(
                    np.asarray([len(t), int(t[0]), int(t[-1])]).tobytes()
                    + accel[:4].tobytes() + accel[-4:].tobytes()).hexdigest()
                key = (root_name, mode, digest)
                if key in seen:
                    dropped.append((str(csv_path), "duplicate content"))
                    continue
                seen.add(key)

                if sidecar is not None:
                    with open(sidecar, encoding="utf-8") as handle:
                        meta = json.load(handle)
                    t_trig = int(meta["t_detect_ns"])
                else:
                    # old layout: IMU spans [trigger - 50 ms, trigger + 50 ms]
                    t_trig = int(round((t.min() + t.max()) / 2))
                t_imp, peak = jerk_peak_time(t, accel * G)
                pairs.append(Pair(
                    csv_path=str(csv_path), wav_path=str(wav_path), json_path=str(sidecar) if sidecar else None,
                    root=root_name, mode=mode, cls=cls, y=CLASSES.index(cls),
                    t_imp_ns=t_imp, t_trig_ns=t_trig, imu_n=len(t)))
    if verbose:
        print(f"scan: {len(pairs)} pairs")
        print("  per class:", dict(sorted(Counter(p.cls for p in pairs).items())))
        print("  per root :", dict(sorted(Counter(p.root for p in pairs).items())))
        print("  per mode :", dict(sorted(Counter(p.mode for p in pairs).items())))
        print("  sidecars :", sum(1 for p in pairs if p.json_path))
        if dropped:
            print(f"  dropped  : {len(dropped)} ->", dropped[:6],
                  ("..." if len(dropped) > 6 else ""))
    return pairs, dropped


# ----------------------------------------------------------------------------- windowing
def _zoh(t_src, values, times):
    """Latest sample at or before each requested time, clamped to the recording edges."""
    index = np.searchsorted(t_src, times, side="right") - 1
    limit = min(len(t_src), len(values)) - 1          # the sample count can be shorter than the
    index = np.clip(index, 0, limit)                  # time grid (short ring buffer at startup)
    return values[index]


def build_windows(t_imp_ns, accel_t, accel_g, gyro_t, gyro_rs, mic_t0_ns, mic, mic_rate,
                  imu_pre_ms=IMU_PRE_MS, imu_post_ms=IMU_POST_MS):
    """Raw model inputs from two timestamped streams: (imu (IMU_N,6), mic (MIC_N,2)).

    Shared by the offline cache builder and by the live server, so the window a model sees on the
    phone is exactly the window it was trained on.  Zero-order hold per sensor; the edge sample is
    held where a stream does not reach (exactly what a short ring buffer does at runtime).
    Accel is in g, gyro in rad/s; mic is int16 counts at `mic_rate`.
    """
    offsets = np.arange(IMU_N) / FS - imu_pre_ms / 1000.0
    grid_ns = int(t_imp_ns) + np.round(offsets * 1e9).astype(np.int64)

    accel = _zoh(accel_t, accel_g, grid_ns)
    if len(gyro_t):
        gyro = _zoh(gyro_t, gyro_rs, grid_ns)
    else:
        gyro = np.zeros((IMU_N, 3))
    imu = np.concatenate([accel, gyro], axis=1)

    return imu, slice_mic(t_imp_ns, mic_t0_ns, mic, mic_rate)


def slice_mic(t_imp_ns, mic_t0_ns, mic, mic_rate):
    """(MIC_N, 2) audio for [t_imp, t_imp + MIC_POST_MS], given the time of audio sample 0."""
    step_ns = 1_000_000_000.0 / mic_rate
    mic_offsets = np.arange(MIC_N)
    if len(mic) == 0:
        return np.zeros((MIC_N, 2))
    mic_times = int(t_imp_ns) + np.round(mic_offsets * step_ns).astype(np.int64)
    mic_src_times = int(mic_t0_ns) + np.round(mic_offsets * step_ns).astype(np.int64)
    return _zoh(mic_src_times, mic, mic_times)


def extract_windows(pair, imu_pre_ms=IMU_PRE_MS, imu_post_ms=IMU_POST_MS, mic_post_ms=MIC_POST_MS):
    """Raw model inputs for one dump: (imu (IMU_N,6), mic (MIC_N,2))."""
    t, accel, gyro, _mag = _read_csv(pair.csv_path)
    accel_g = accel / G
    if len(gyro) != len(t):
        # gyro rows share the accel timestamps in every dump; fall back to a timestamp hold
        gyro_t, gyro_v = t[:len(gyro)], gyro
    else:
        gyro_t, gyro_v = t, gyro
    mic, mic_rate = _read_wav(pair.wav_path)
    if pair.json_path is not None:
        with open(pair.json_path, encoding="utf-8") as handle:
            mic_start_ns = int(json.load(handle)["mic_window_ns"][0])
    else:
        mic_start_ns = pair.t_trig_ns                 # old layout: audio starts at the trigger
    return build_windows(pair.t_imp_ns, t, accel_g, gyro_t, gyro_v, mic_start_ns, mic, mic_rate,
                         imu_pre_ms, imu_post_ms)


def find_impact(t_imu, imu_values, t_from_ns, t_to_ns):
    """Time of the strongest |d accel/dt| inside [t_from_ns, t_to_ns] (the live anchor search)."""
    if len(t_imu) < 5:
        return None, 0.0
    mask = (t_imu >= t_from_ns) & (t_imu <= t_to_ns)
    if mask.sum() < 4:
        return None, 0.0
    times = t_imu[mask]
    values = imu_values[mask]
    dt = np.diff(times) / 1e9
    valid = dt > 0
    if valid.sum() < 3:
        return None, 0.0
    derivative = np.diff(values[:, :3], axis=0)[valid] / dt[valid][:, None]
    magnitude = np.linalg.norm(derivative, axis=1)
    index = int(np.argmax(magnitude))
    return int(times[1:][valid][index]), float(magnitude[index])


def build_cache(pairs, path, verbose=True):
    imu = np.zeros((len(pairs), IMU_N, 6), np.float32)
    mic = np.zeros((len(pairs), MIC_N, 2), np.float32)
    bad = []
    for index, pair in enumerate(pairs):
        try:
            a, m = extract_windows(pair)
        except Exception as error:                       # keep going, report at the end
            bad.append((pair.name, repr(error)))
            continue
        imu[index] = a
        mic[index] = m
        if verbose and (index + 1) % 300 == 0:
            print(f"    {index + 1}/{len(pairs)}")
    y = np.array([p.y for p in pairs], np.int64)
    root = np.array([p.root for p in pairs])
    mode = np.array([p.mode for p in pairs])
    name = np.array([p.name for p in pairs])
    ok = np.ones(len(pairs), bool)
    for index, pair in enumerate(pairs):
        if any(pair.name == b[0] for b in bad):
            ok[index] = False
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, imu=imu, mic=mic, y=y, root=root, mode=mode, name=name, ok=ok)
    with open(path + ".pkl", "wb") as handle:
        pickle.dump(dict(pairs=pairs, classes=CLASSES, imu_n=IMU_N, mic_n=MIC_N,
                         imu_pre_ms=IMU_PRE_MS, imu_post_ms=IMU_POST_MS,
                         mic_post_ms=MIC_POST_MS, mic_rate=MIC_RATE, fs=FS,
                         bad=bad), handle)
    if verbose:
        print(f"cache: {int(ok.sum())}/{len(pairs)} ok -> {path} "
              f"({os.path.getsize(path) / 1e6:.1f} MB)")
        if bad:
            print("  failed:", bad[:5])
    return dict(imu=imu, mic=mic, y=y, root=root, mode=mode, name=name, ok=ok)


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    with open(path + ".pkl", "rb") as handle:
        meta = pickle.load(handle)
    return dict(arrays=arrays, meta=meta)


def prepare(roots, cache_path, force=False, verbose=True):
    if os.path.exists(cache_path) and os.path.exists(cache_path + ".pkl") and not force:
        cache = load_cache(cache_path)
        if verbose:
            print(f"cache: reusing {cache_path} ({len(cache['arrays']['y'])} pairs)")
        return cache
    pairs, _dropped = scan(roots, verbose)
    arrays = build_cache(pairs, cache_path, verbose)
    return dict(arrays=arrays, meta=dict(pairs=pairs, classes=CLASSES, imu_n=IMU_N, mic_n=MIC_N))


# ----------------------------------------------------------------------------- splits
def make_split(cache, seed=69, test_frac=0.15, folds=5):
    """15 % test + K folds on the rest, grouped by file and stratified by class x root."""
    y = cache["arrays"]["y"]
    root = cache["arrays"]["root"]
    ok = cache["arrays"]["ok"]
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for index in np.where(ok)[0]:
        groups[(int(y[index]), str(root[index]))].append(int(index))
    test, dev_groups = [], []
    for key in sorted(groups):
        items = groups[key]
        rng.shuffle(items)
        n_test = max(1, int(round(test_frac * len(items)))) if len(items) >= 4 else 0
        test += items[:n_test]
        dev_groups.append(items[n_test:])
    fold_ids = [[] for _ in range(folds)]
    for items in dev_groups:
        order = np.arange(len(items))
        rng.shuffle(order)
        for position, item_index in enumerate(order):
            fold_ids[position % folds].append(items[item_index])
    dev = sorted(i for fold in fold_ids for i in fold)
    folds_out = [dict(train=sorted(set(dev) - set(fold)), val=sorted(fold)) for fold in fold_ids]
    return dict(test=sorted(test), dev=dev, folds=folds_out)


def split_summary(cache, split):
    y = cache["arrays"]["y"]
    root = cache["arrays"]["root"]
    def describe(ids):
        return (f"{len(ids):4d} files, "
                f"{dict(sorted(Counter(CLASSES[y[i]] for i in ids).items()))}, "
                f"{dict(sorted(Counter(str(root[i]) for i in ids).items()))}")
    lines = [f"  test   {describe(split['test'])}"]
    for index, fold in enumerate(split["folds"]):
        lines.append(f"  fold{index}  val {describe(fold['val'])}")
    return "\n".join(lines)
