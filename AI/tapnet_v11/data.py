"""TapNet v11 — IMU-only tap classifier with a reject class.

Model: the v9 hybrid (BiGRU + attention  ‖  average-pooled MLP branch → fused head), IMU only, with
the MLP branch made smaller so the forward pass is quick.

Input: the **same window for every data source** so both datasets can be mixed:

    IMU grid at 400 Hz, 41 raw samples (accel in g, gyro in rad/s), spanning
    impact - 50 ms … impact + 50 ms, zero-order hold per sensor, edge sample held.

That is exactly what the new `Mark/recordings*` dumps provide, and it can be sliced out of the older
continuous `AI/<class>/` recordings (which are 5 s long), so nothing is thrown away.

Labels (`none, left, right, up, down, front`):
  * a tap recording  -> its class, anchored on the jerk peak
  * a `*_reject` folder (back / move / change_hand) -> `none`
  * **silence windows** sampled from the quiet parts of the old continuous recordings -> `none`
    (this is the "silence before the tap" the recordings contain; the tap itself is excluded)
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

G = 9.80665
FS = 400
PRE_MS = 50.0
POST_MS = 50.0
GRID_N = int(round((PRE_MS + POST_MS) / 1000.0 * FS)) + 1        # 41 raw samples

CLASSES = ["none", "left", "right", "up", "down", "front"]
TAP0 = 1
MODE_MAP = {"top": "up", "bottom": "down"}

# old continuous recordings (5 s, ~400 Hz, one file per tap)
V9_ROOTS = ["up", "down", "left", "right", "front", "More", "More2", "SensorLogger"]
# new event dumps (100 ms IMU around the trigger)
MARK_ROOTS = ["Mark/recordings", "Mark/recordings2"]
REJECT_ROOTS = ["Mark/rejects"]          # 5 s continuous reject recordings (old-style CSVs)

SILENCE_PER_RECORDING = 6            # negative windows sampled per continuous recording
NONE_TARGET = 370                     # total `none` windows kept: all rejects first, silence fills up
SILENCE_GUARD_MS = 150.0             # keep this far away from the tap
SILENCE_MAX_JERK = 200.0             # m/s^3: a real detector floor is >= 300
SILENCE_SCAN_STEP_MS = 25.0


@dataclass
class Event:
    source: str          # recording group, e.g. "v9/More2", "mark/recordings"
    path: str
    cls: str
    y: int
    kind: str            # "tap" | "silence" | "reject"
    anchor_ns: int
    name: str


# ----------------------------------------------------------------------------- parsing
def read_imu(path):
    """(accel_t, accel_g, gyro_t, gyro_rs) from a dump or a continuous recording."""
    t, a, g = [], [], []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 5 or row[0] == "t_ns":
                continue
            sensor = row[1]
            try:
                ts = int(row[0]); x, y, z = float(row[2]), float(row[3]), float(row[4])
            except ValueError:
                continue
            if sensor == "accel":
                t.append(ts); a.append((x, y, z))
            elif sensor == "gyro":
                g.append((ts, x, y, z))
    t = np.asarray(t, np.int64)
    a = np.asarray(a, np.float64) / G
    if g:
        g = np.asarray(g, np.float64)
        return t, a, g[:, 0].astype(np.int64), g[:, 1:]
    return t, a, np.zeros(0, np.int64), np.zeros((0, 3))


def jerk_peak(t, accel_g, from_ns=None, to_ns=None):
    """(time, magnitude) of the strongest |d accel/dt|."""
    if len(t) < 5:
        return (int(t[-1]) if len(t) else 0), 0.0
    mask = np.ones(len(t), bool)
    if from_ns is not None:
        mask &= t >= from_ns
    if to_ns is not None:
        mask &= t <= to_ns
    times, values = t[mask], accel_g[mask] * G
    if len(times) < 5:
        return int(t[-1]), 0.0
    dt = np.diff(times) / 1e9
    ok = dt > 0
    if ok.sum() < 3:
        return int(times[-1]), 0.0
    derivative = np.diff(values, axis=0)[ok] / dt[ok][:, None]
    magnitude = np.linalg.norm(derivative, axis=1)
    index = int(np.argmax(magnitude))
    return int(times[1:][ok][index]), float(magnitude[index])


def _zoh(t_src, values, times):
    index = np.searchsorted(t_src, times, side="right") - 1
    index = np.clip(index, 0, min(len(t_src), len(values)) - 1)
    return values[index]


def window(t, accel_g, gyro_t, gyro_rs, anchor_ns):
    """(GRID_N, 6) raw window centred on the anchor: accel g, gyro rad/s."""
    offsets = np.arange(GRID_N) / FS - PRE_MS / 1000.0
    grid = int(anchor_ns) + np.round(offsets * 1e9).astype(np.int64)
    accel = _zoh(t, accel_g, grid)
    gyro = _zoh(gyro_t, gyro_rs, grid) if len(gyro_t) else np.zeros((GRID_N, 3))
    return np.concatenate([accel, gyro], axis=1).astype(np.float32)


# ----------------------------------------------------------------------------- scanning
def mode_class(mode):
    mode = MODE_MAP.get(mode, mode)
    if mode in CLASSES[1:]:
        return mode
    if mode.endswith("_reject") or mode.startswith("reject_"):
        return "none"
    if mode == "none":
        return "none"
    return None


def scan_v9(root, verbose=True):
    """Taps and silence windows from the old continuous recordings."""
    root_path = Path(root)
    events, dropped = [], []
    seen = set()
    for csv_path in sorted(root_path.glob("tap_*_*.csv")):
        import re
        match = re.match(r"tap_([A-Za-z]+)_(\d+)\.csv$", csv_path.name)
        if not match:
            continue
        mode = match.group(1).lower()
        cls = mode_class(mode)
        if cls is None or cls == "none":
            dropped.append((str(csv_path), f"class {mode} not a tap"))
            continue
        digest = hashlib.md5(csv_path.read_bytes()).hexdigest()
        if digest in seen:
            dropped.append((str(csv_path), "duplicate"))
            continue
        seen.add(digest)

        t, accel, gyro_t, gyro_rs = read_imu(csv_path)
        if len(t) < 200:
            dropped.append((str(csv_path), "too short"))
            continue
        peak_ns, strength = jerk_peak(t, accel)
        if strength < 800.0:                      # the tap must be visible in the IMU
            dropped.append((str(csv_path), f"weak jerk {strength:.0f}"))
            continue
        source = f"v9/{root_path.name}"
        events.append(Event(source, str(csv_path), cls, CLASSES.index(cls), "tap", peak_ns,
                            f"{root_path.name}/{csv_path.stem}"))

        # silence negatives from the quiet parts of the same recording
        accepted = 0
        step = int(SILENCE_SCAN_STEP_MS * 1e6)
        guard = int(SILENCE_GUARD_MS * 1e6)
        for anchor in range(int(t[0]) + int(0.1e9), int(t[-1]) - int(0.1e9), step):
            if abs(anchor - peak_ns) < guard:
                continue
            _, strength_here = jerk_peak(t, accel, anchor - 60_000_000, anchor + 60_000_000)
            if strength_here > SILENCE_MAX_JERK:
                continue
            events.append(Event(source, str(csv_path), "none", 0, "silence", int(anchor),
                                f"{root_path.name}/{csv_path.stem}#s{accepted}"))
            accepted += 1
            if accepted >= SILENCE_PER_RECORDING:
                break
    if verbose:
        print(f"  v9/{root_path.name}: {sum(1 for e in events if e.kind == 'tap')} taps, "
              f"{sum(1 for e in events if e.kind == 'silence')} silence, "
              f"{len(dropped)} dropped")
    return events, dropped


def scan_mark(root, verbose=True):
    """Taps, rejects and (no silence: a 100 ms dump has none) from the new dumps."""
    root_path = Path(root)
    events, dropped = [], []
    seen = set()
    motion_root = root_path / "fft" / "motion_sensors"
    if not motion_root.is_dir():
        return events, dropped
    for mode_dir in sorted(p for p in motion_root.glob("*") if p.is_dir()):
        mode = mode_dir.name
        cls = mode_class(mode)
        if cls is None:
            dropped.append((str(mode_dir), f"unknown mode {mode}"))
            continue
        for csv_path in sorted(mode_dir.glob("*.csv")):
            t, accel, gyro_t, gyro_rs = read_imu(csv_path)
            if len(t) < 10:
                dropped.append((str(csv_path), "too few rows"))
                continue
            digest = hashlib.md5(
                np.asarray([len(t), int(t[0]), int(t[-1])]).tobytes()
                + accel[:4].tobytes() + accel[-4:].tobytes()).hexdigest()
            if (mode, digest) in seen:
                dropped.append((str(csv_path), "duplicate"))
                continue
            seen.add((mode, digest))
            sidecar = csv_path.with_suffix(".json")
            if sidecar.is_file():
                with open(sidecar, encoding="utf-8") as handle:
                    anchor = int(json.load(handle)["t_detect_ns"])
                anchor, _ = jerk_peak(t, accel, anchor - 300_000_000, anchor + 60_000_000)
                if anchor is None:
                    anchor = int(t[len(t) // 2])
            else:
                anchor, _ = jerk_peak(t, accel)
            kind = "reject" if cls == "none" else "tap"
            source = f"mark/{root_path.name}"
            events.append(Event(source, str(csv_path), cls, CLASSES.index(cls), kind, anchor,
                                f"{root_path.name}/{mode}/{csv_path.stem}"))
    if verbose:
        print(f"  mark/{root_path.name}: {sum(1 for e in events if e.kind == 'tap')} taps, "
              f"{sum(1 for e in events if e.kind == 'reject')} rejects")
    return events, dropped


def scan_rejects(root, verbose=True):
    """Event dumps under `Mark/rejects/<kind>/NNNN.csv` (100 ms IMU around a rejected trigger).

    Same layout as `Mark/recordings`: one `none` / `reject` event per file, anchored on the
    centre of the dump (a rejected trigger has no jerk peak to anchor on).
    """
    root_path = Path(root)
    events, dropped = [], []
    for kind_dir in sorted(p for p in root_path.glob("*") if p.is_dir()):
        mode = kind_dir.name
        for csv_path in sorted(kind_dir.glob("*.csv")):
            try:
                t, accel, gyro_t, gyro_rs = read_imu(csv_path)
            except Exception as error:
                dropped.append((str(csv_path), repr(error)))
                continue
            if len(t) < 10:
                dropped.append((str(csv_path), "too few rows"))
                continue
            anchor = int(t[len(t) // 2])
            events.append(Event(f"mark/{root_path.name}", str(csv_path), "none", 0,
                                "reject", anchor, f"{root_path.name}/{mode}/{csv_path.stem}"))
    if verbose:
        print(f"  {root}: {len(events)} reject windows from "
              f"{len(set(e.path for e in events))} recordings "
              f"({dict(Counter(e.name.split('/')[2] for e in events))})")
    return events, dropped


def scan(roots_v9=V9_ROOTS, roots_mark=MARK_ROOTS, reject_roots=REJECT_ROOTS, verbose=True):
    events, dropped = [], []
    for root in roots_v9:
        if Path(root).is_dir():
            got, lost = scan_v9(root, verbose)
            events += got; dropped += lost
        elif verbose:
            print(f"  v9/{root}: missing")
    for root in roots_mark:
        if Path(root).is_dir():
            got, lost = scan_mark(root, verbose)
            events += got; dropped += lost
        elif verbose:
            print(f"  {root}: missing")
    for root in reject_roots:
        if Path(root).is_dir():
            got, lost = scan_rejects(root, verbose)
            events += got; dropped += lost
        elif verbose:
            print(f"  {root}: missing")
    if verbose:
        print(f"scan: {len(events)} events")
        print("  per class:", dict(sorted(Counter(e.cls for e in events).items())))
        print("  per kind :", dict(sorted(Counter(e.kind for e in events).items())))
        print("  per source:", dict(sorted(Counter(e.source for e in events).items())))
    return events, dropped


def cap_none(events, target=None, seed=69, verbose=True):
    """`target=None` -> the average tap-class count (v12's rule: keeps the classes balanced even
    when new recordings change how many taps exist)."""
    """Keep every `reject` window and fill the rest of the `none` budget with silence windows.

    The silence windows are drawn at most one per recording, so the remaining negatives are spread
    over as many different recordings (rooms, phones, sessions) as possible instead of piling up on a
    few.
    """
    rejects = [e for e in events if e.kind == "reject"]
    silence = [e for e in events if e.kind == "silence"]
    others = [e for e in events if e.kind not in ("reject", "silence")]
    if target is None:
        tap_counts = Counter(e.cls for e in others if e.kind == "tap")
        target = int(round(sum(tap_counts.values()) / max(1, len(tap_counts))))
        if verbose:
            print(f"none target: average of the tap classes = {target}")
    reject_quota = target if target * 4 < len(rejects) else int(round(target * 0.75))
    if len(rejects) > reject_quota:
        # rejects alone exceed their quota: subsample to it, stratified by kind x source,
        # and leave the remaining quarter of the budget to silence (both kinds matter)
        target_rejects = reject_quota
        rng = np.random.default_rng(seed)
        groups = {}
        for event in rejects:
            groups.setdefault((event.name.split("/")[1], event.source), []).append(event)
        kept_rejects, total = [], sum(len(v) for v in groups.values())
        for key, group in sorted(groups.items()):
            quota = max(1, int(round(target_rejects * len(group) / total)))
            order = rng.permutation(len(group))
            kept_rejects += [group[i] for i in order[:quota]]
        if len(kept_rejects) > target_rejects:
            kept_rejects = [kept_rejects[i] for i in rng.permutation(len(kept_rejects))[:target_rejects]]
        rejects = kept_rejects
        if verbose:
            print(f"none cap: {len(rejects)} rejects subsampled "
                  f"(of {sum(len(v) for v in groups.values())}) to quota {target_rejects}")
    keep_silence = max(0, target - len(rejects))
    if len(silence) <= keep_silence:
        kept_silence = silence
    else:
        by_recording = {}
        for event in silence:
            by_recording.setdefault(event.path, []).append(event)
        recordings = sorted(by_recording)
        rng = np.random.default_rng(seed)
        rng.shuffle(recordings)
        kept_silence = []
        for path in recordings:
            if len(kept_silence) >= keep_silence:
                break
            kept_silence.append(by_recording[path][0])          # one window per recording
        if len(kept_silence) < keep_silence:                    # top up only if there were too few
            leftovers = [e for path in recordings for e in by_recording[path][1:]]
            rng.shuffle(leftovers)
            kept_silence += leftovers[:keep_silence - len(kept_silence)]
    kept = others + rejects + kept_silence
    if verbose:
        print(f"none cap: {len(rejects)} rejects + {len(kept_silence)} silence "
              f"(of {len(silence)}) = {len(rejects) + len(kept_silence)} `none` windows")
    return kept


# ----------------------------------------------------------------------------- cache
def build_cache(events, path, verbose=True):
    windows = np.zeros((len(events), GRID_N, 6), np.float32)
    bad = []
    cache_imu = {}
    for index, event in enumerate(events):
        try:
            if event.path not in cache_imu:
                cache_imu[event.path] = read_imu(event.path)
            cache_imu = {event.path: cache_imu[event.path]} if len(cache_imu) > 64 else cache_imu
            t, accel, gyro_t, gyro_rs = cache_imu[event.path]
            windows[index] = window(t, accel, gyro_t, gyro_rs, event.anchor_ns)
        except Exception as error:
            bad.append((event.name, repr(error)))
        if verbose and (index + 1) % 500 == 0:
            print(f"    {index + 1}/{len(events)}")
    y = np.array([e.y for e in events], np.int64)
    source = np.array([e.source for e in events])
    kind = np.array([e.kind for e in events])
    name = np.array([e.name for e in events])
    ok = np.array([not any(e.name == b[0] for b in bad) for e in events])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, imu=windows, y=y, source=source, kind=kind, name=name, ok=ok)
    with open(path + ".pkl", "wb") as handle:
        pickle.dump(dict(events=events, classes=CLASSES, grid_n=GRID_N, fs=FS,
                         pre_ms=PRE_MS, post_ms=POST_MS, bad=bad), handle)
    if verbose:
        print(f"cache: {int(ok.sum())}/{len(events)} ok -> {path} "
              f"({os.path.getsize(path) / 1e6:.1f} MB)")
        if bad:
            print("  failed:", bad[:5])
    return dict(imu=windows, y=y, source=source, kind=kind, name=name, ok=ok)


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    with open(path + ".pkl", "rb") as handle:
        meta = pickle.load(handle)
    return dict(arrays=arrays, meta=meta)


def prepare(cache_path, force=False, verbose=True, none_target=NONE_TARGET, **scan_kwargs):
    if os.path.exists(cache_path) and os.path.exists(cache_path + ".pkl") and not force:
        cache = load_cache(cache_path)
        if verbose:
            print(f"cache: reusing {cache_path} ({len(cache['arrays']['y'])} events)")
        return cache
    events, _dropped = scan(verbose=verbose, **scan_kwargs)
    events = cap_none(events, target=none_target, verbose=verbose)
    arrays = build_cache(events, cache_path, verbose)
    return dict(arrays=arrays, meta=dict(events=events, classes=CLASSES))


def make_split(cache, seed=69, test_frac=0.15, folds=5):
    """15 % untouched test + K folds on the rest, grouped by file and stratified by class x source."""
    y = cache["arrays"]["y"]
    source = cache["arrays"]["source"]
    name = cache["arrays"]["name"]
    ok = cache["arrays"]["ok"]
    group_of = {}
    for index in np.where(ok)[0]:
        key = str(name[index]).split("#")[0].split("/")[0]          # recording-level grouping
        group_of.setdefault((int(y[index]), str(source[index]), key), []).append(int(index))
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    for (label, src, _group), items in group_of.items():
        strata[(label, src)].extend(items)
    test, dev_groups = [], []
    for key in sorted(strata):
        items = strata[key]
        rng.shuffle(items)
        n_test = max(1, int(round(test_frac * len(items)))) if len(items) >= 6 else 0
        test += items[:n_test]
        dev_groups.append(items[n_test:])
    fold_ids = [[] for _ in range(folds)]
    for items in dev_groups:
        order = np.arange(len(items))
        rng.shuffle(order)
        for position, item in enumerate(order):
            fold_ids[position % folds].append(items[item])
    dev = sorted(i for fold in fold_ids for i in fold)
    return dict(test=sorted(test), dev=dev,
                folds=[dict(train=sorted(set(dev) - set(fold)), val=sorted(fold)) for fold in fold_ids])


def split_summary(cache, split):
    y = cache["arrays"]["y"]
    source = cache["arrays"]["source"]
    kind = cache["arrays"]["kind"]
    def describe(ids):
        return (f"{len(ids):5d} files | classes "
                f"{dict(sorted(Counter(CLASSES[y[i]] for i in ids).items()))} | "
                f"kinds {dict(sorted(Counter(str(kind[i]) for i in ids).items()))}")
    lines = [f"  test  {describe(split['test'])}"]
    for index, fold in enumerate(split["folds"]):
        lines.append(f"  fold{index} val {describe(fold['val'])}")
    return "\n".join(lines)
