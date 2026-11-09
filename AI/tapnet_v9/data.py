"""Data pipeline for the peak-gated 400 Hz tap classifier.

What is cached
--------------
For every unique recording we run a line-by-line port of `PeakDetection.cs` at
several detector thresholds ("floors") and, for every *taken* trigger, extract a
single **context** window.  The context is a 400 Hz zero-order-hold strip that
starts `WMAX/FS` before `impact + 20 ms` and ends at `impact + 100 ms`:

    context[k] = latest sensor sample at  impact + 20ms + (k - WMAX)/FS

Any real window of length W ending `delay` ms after the impact is therefore an
exact slice of the context:

    window = context[WMAX - W + j : WMAX + j + 1],   j = (delay-20ms) * FS / 1000

This keeps the cache at a few tens of MB while allowing a dense delay sweep
(2.5 ms = one native sample at 400 Hz), several window lengths and several
detector floors during training/evaluation without re-reading the CSVs.

Labels
------
* a trigger within 80 ms of the recording's tap jerk peak -> that tap class
* every other trigger (handling, ring-down, other taps) -> `none`
* recordings in a `slide/` folder -> their class is `none` (all triggers are negatives)

Splits are grouped by recording (never by window) and stratified by
(class, source-folder) so no near-duplicate window leaks between train/val/test.
"""

from __future__ import annotations

import glob
import hashlib
import math
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- constants
G = 9.80665
FS = 400                          # model grid rate (Hz); all four phones sample ~400 Hz
WIN_S_MAX = 0.50                  # longest window the cache supports (s)
DELAY_LO_MS = 20.0                # window ends this long after the detector impact
DELAY_HI_MS = 100.0
DELAY_STEP_MS = 2.5               # one native sample at 400 Hz
DELAYS_MS = np.arange(DELAY_LO_MS, DELAY_HI_MS + 1e-9, DELAY_STEP_MS).astype(np.float32)
NDELAY = len(DELAYS_MS) - 1       # 32
WMAX = int(round(WIN_S_MAX * FS))  # 200
CTX_LEN = WMAX + NDELAY + 1       # 233

COOL_S = 0.26                     # Unity cooldown between taken triggers
ON_TAP_S = 0.08                   # a trigger this close to the jerk peak is the tap
PEAK_PAD_S = 0.01                 # samples needed around a window

CLASSES_ALL = ["none", "left", "right", "up", "down", "front"]
TAP_CLASSES = ["left", "right", "up", "down", "front"]
TAP0_ALL = 1
LABEL_MAP = {"top": "up", "bottom": "down", "slide": "none"}
SKIP_DIRS = {"Old", "Devices", ".venv", "__pycache__", "cache_v9", "logs", "checkpoints", "tapnet_v9"}

# detector floors used for the cache (m/s^3, same units as PeakDetector.Threshold)
FLOORS = [100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 750.0, 1000.0]
# floors the model is trained on: includes weak/false triggers and timing shifts
TRAIN_FLOORS = [100.0, 150.0, 200.0, 300.0, 500.0]


# ----------------------------------------------------------------------------- recordings
@dataclass
class Recording:
    path: str
    source: str
    cls: str
    y_cls: int
    tp: Optional[float]
    ratio: float
    t_start: float
    t_end: float
    dur: float
    rate_acc: float
    rate_gyr: float
    n_trig: dict = field(default_factory=dict)

    @property
    def is_tap(self) -> bool:
        return self.cls in TAP_CLASSES


def _rel(path: str, root: str) -> str:
    try:
        return os.path.relpath(path, root)
    except ValueError:
        return path


def load_recording(path: str) -> Optional[dict]:
    """Load one CSV. Accel -> g, gyro -> rad/s. Times relative to the TAP marker."""
    try:
        df = pd.read_csv(path, usecols=["t_ns", "sensor", "x", "y", "z"])
    except Exception:
        return None
    mk = df[df.sensor == "marker"]
    z = mk.loc[mk.x == 0, "t_ns"]
    if z.empty:
        return None
    t0 = float(z.iloc[0])
    rec = {}
    for s, scale in (("accel", 1.0 / G), ("gyro", 1.0)):
        d = df[df.sensor == s].drop_duplicates("t_ns").sort_values("t_ns")
        if len(d) < 200:
            return None
        t = (d.t_ns.values.astype(np.float64) - t0) / 1e9
        x = d[["x", "y", "z"]].values.astype(np.float64) * scale
        rec[s] = (t, x)
    ta, tg = rec["accel"][0], rec["gyro"][0]
    rec["t_start"] = float(max(ta[0], tg[0]))
    rec["t_end"] = float(min(ta[-1], tg[-1]))
    if rec["t_end"] - rec["t_start"] < 0.8:
        return None
    rec["rate_acc"] = float((len(ta) - 1) / max(ta[-1] - ta[0], 1e-9))
    rec["rate_gyr"] = float((len(tg) - 1) / max(tg[-1] - tg[0], 1e-9))
    return rec


def find_peak(rec: dict, search=(-0.5, 0.5)) -> tuple[float, float]:
    """Tap jerk peak near the TAP marker, and its strength over the quiet baseline.

    Only used to label triggers, never as a model input.
    """
    t, a = rec["accel"]
    j = np.linalg.norm(np.diff(a, axis=0), axis=1)
    j = np.convolve(j, np.ones(3) / 3.0, "same")
    tj = t[1:]
    base = np.median(j[tj < -0.3]) + 1e-9 if np.any(tj < -0.3) else np.median(j) + 1e-9
    m = (tj >= search[0]) & (tj <= search[1])
    if not np.any(m):
        m = np.ones(len(tj), bool)
    k = int(np.where(m)[0][np.argmax(j[m])])
    return float(tj[k]), float(j[k] / base)


def _derivative(rec: dict) -> np.ndarray:
    """Per-sample accel derivative in m/s^3, exactly like PeakDetector: (x-prev)/dt."""
    t, a = rec["accel"]
    a = a * G
    D = np.full((len(t), 3), np.nan, np.float64)
    dt = np.diff(t)
    ok = dt > 0
    Dv = D[1:]
    Dv[ok] = np.diff(a, axis=0)[ok] / dt[ok][:, None]
    return D


def detector_triggers(rec: dict, thr: float, D: Optional[np.ndarray] = None) -> list[float]:
    """Line-by-line port of PeakDetector.ProcessDataPoint/DetectPeak.

    Returns the impact time (centre sample) of every trigger, in seconds.
    """
    if D is None:
        D = _derivative(rec)
    t = rec["accel"][0]
    n = len(t)
    A = np.nan_to_num(np.abs(D), nan=0.0).max(1)
    cand = np.where(A > thr)[0] + 2            # when sample j arrives it decides on j-2
    out: list[float] = []
    last = -10 ** 9
    for i in cand:
        if i < 4 or i > n - 1:
            continue
        if i < last + 11:                       # 10-sample cooldown (set on every centre exceedance)
            continue
        last = i
        H = D[i - 4:i + 1]                      # history: centre +-2
        Hm = np.where(np.isnan(H), -1.0, np.abs(H))
        if Hm.max() < 0:                        # all NaN
            continue
        ax, pi = np.unravel_index(np.argmax(Hm.T), Hm.T.shape)   # axis-major, like the C# loops
        pv = H[pi, ax]
        if pv == 0 or not np.any(H[:, ax] * pv < 0):              # needs an opposite-sign peak
            continue
        out.append(float(t[i - 2]))
    return out


def taken_triggers(rec: dict, thr: float, D: Optional[np.ndarray] = None) -> list[float]:
    """Detector triggers after Unity's 260 ms cooldown between taken triggers."""
    out: list[float] = []
    last = -1e9
    for imp in detector_triggers(rec, thr, D):
        if imp - last >= COOL_S:
            out.append(imp)
            last = imp
    return out


def scan_recordings(root: str, verbose: bool = True) -> list[Recording]:
    """Find, dedupe (md5), load and run the detector on every usable recording."""
    t0 = time.time()
    paths = sorted(glob.glob(os.path.join(root, "**", "tap_*_*.csv"), recursive=True))
    seen: set[str] = set()
    recs: list[Recording] = []
    dropped: list[tuple[str, str]] = []
    dup = 0
    for path in paths:
        parts = set(os.path.relpath(path, root).split(os.sep)[:-1])
        if parts & SKIP_DIRS:
            continue
        m = re.match(r"tap_([A-Za-z]+)_(\d+)\.csv$", os.path.basename(path))
        if not m:
            continue
        cls = LABEL_MAP.get(m.group(1).lower(), m.group(1).lower())
        if cls not in CLASSES_ALL:
            continue
        try:
            h = hashlib.md5(open(path, "rb").read()).hexdigest()
        except OSError:
            continue
        if h in seen:
            dup += 1
            continue
        seen.add(h)
        rec = load_recording(path)
        if rec is None:
            dropped.append((path, "bad/short"))
            continue
        if cls in TAP_CLASSES:
            tp, ratio = find_peak(rec)
        else:
            tp, ratio = None, float("nan")
        D = _derivative(rec)
        trigs = {f: taken_triggers(rec, f, D) for f in FLOORS}
        if not any(trigs.values()):
            dropped.append((path, "detector never fires at any floor"))
            continue
        src = os.path.dirname(os.path.relpath(path, root)).replace(os.sep, "/") or "."
        recs.append(Recording(
            path=os.path.relpath(path, root), source=src, cls=cls, y_cls=CLASSES_ALL.index(cls),
            tp=tp, ratio=ratio, t_start=rec["t_start"], t_end=rec["t_end"],
            dur=rec["t_end"] - rec["t_start"], rate_acc=rec["rate_acc"], rate_gyr=rec["rate_gyr"],
            n_trig={int(f): len(v) for f, v in trigs.items()},
        ))
    if verbose:
        print(f"scan: {len(paths)} csv, {dup} exact duplicates removed, {len(recs)} unique recordings "
              f"({time.time()-t0:.1f}s)")
        print("      per class:", dict(Counter(r.cls for r in recs)))
        print("      per source:", dict(Counter(r.source for r in recs)))
        if dropped:
            print("      dropped:", dropped[:10], ("... +%d" % (len(dropped) - 10)) if len(dropped) > 10 else "")
    return recs


# ----------------------------------------------------------------------------- contexts
def _zoh(t_src: np.ndarray, x_src: np.ndarray, times: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(t_src, times, side="right") - 1
    return x_src[np.clip(idx, 0, len(t_src) - 1)]


def build_context(rec: dict, impact: float) -> np.ndarray:
    """(CTX_LEN, 6) raw context around one impact, on the runtime grid."""
    times = impact + DELAY_LO_MS / 1000.0 + (np.arange(CTX_LEN) - WMAX) / FS
    return np.concatenate([_zoh(rec["accel"][0], rec["accel"][1], times),
                           _zoh(rec["gyro"][0], rec["gyro"][1], times)], 1).astype(np.float32)


def build_cache(root: str, recs: list[Recording], path: str, verbose: bool = True) -> dict:
    """Extract one context per (recording, floor, taken trigger) and cache to .npz."""
    t0 = time.time()
    ctx, y, floors, rec_ix, imp = [], [], [], [], []
    for ri, r in enumerate(recs):
        if r.is_tap:
            tp = r.tp
        else:
            tp = None
        raw = load_recording(os.path.join(root, r.path))
        if raw is None:
            continue
        D = _derivative(raw)
        for f in FLOORS:
            for t in taken_triggers(raw, f, D):
                c = r.y_cls if (tp is not None and abs(t - tp) <= ON_TAP_S) else 0
                ctx.append(build_context(raw, t))
                y.append(c)
                floors.append(f)
                rec_ix.append(ri)
                imp.append(t)
        if verbose and (ri + 1) % 50 == 0:
            print(f"      {ri+1}/{len(recs)} recordings, {len(ctx)} contexts ({time.time()-t0:.1f}s)")
    ctx_a = np.stack(ctx).astype(np.float32) if ctx else np.zeros((0, CTX_LEN, 6), np.float32)
    arrays = dict(ctx=ctx_a, y=np.asarray(y, np.int8), floor=np.asarray(floors, np.float32),
                  rec=np.asarray(rec_ix, np.int32), imp=np.asarray(imp, np.float32))
    np.savez(path, **arrays)
    meta = dict(root=root, fs=FS, wmax=WMAX, ctx_len=CTX_LEN, delay_lo=DELAY_LO_MS, delay_hi=DELAY_HI_MS,
                floors=FLOORS, classes=CLASSES_ALL, recs=recs, built=time.time())
    with open(path + ".pkl", "wb") as f:
        pickle.dump(meta, f)
    if verbose:
        print(f"cache: {len(ctx_a)} contexts, {ctx_a.nbytes/1e6:.1f} MB -> {path} ({time.time()-t0:.1f}s)")
        print("       contexts per floor:", {int(f): int((arrays['floor'] == f).sum()) for f in FLOORS})
        print("       tap contexts:", int((arrays['y'] > 0).sum()), " none contexts:", int((arrays['y'] == 0).sum()))
    return dict(arrays=arrays, meta=meta)


def load_cache(path: str) -> dict:
    z = np.load(path)
    arrays = {k: z[k] for k in z.files}
    with open(path + ".pkl", "rb") as f:
        meta = pickle.load(f)
    return dict(arrays=arrays, meta=meta)


def prepare(root: str, cache_path: str, force: bool = False, verbose: bool = True) -> dict:
    if os.path.exists(cache_path) and os.path.exists(cache_path + ".pkl") and not force:
        c = load_cache(cache_path)
        if verbose:
            m = c["meta"]
            print(f"cache: reusing {cache_path} ({len(c['arrays']['y'])} contexts, fs={m['fs']} Hz, "
                  f"{len(m['recs'])} recordings)")
        return c
    recs = scan_recordings(root, verbose)
    return build_cache(root, recs, cache_path, verbose)


# ----------------------------------------------------------------------------- splits
def make_split(recs: list[Recording], seed: int = 69, test_frac: float = 0.15, folds: int = 5) -> dict:
    """Grouped, stratified split: outer test + K folds over the remaining recordings."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        groups[(r.cls, r.source)].append(i)
    test_idx: list[int] = []
    dev_groups: list[list[int]] = []
    for key in sorted(groups):
        g = np.array(groups[key])
        rng.shuffle(g)
        n_test = max(1, int(round(test_frac * len(g)))) if len(g) >= 3 else 0
        test_idx += g[:n_test].tolist()
        dev_groups.append(g[n_test:].tolist())
    # round-robin folds, so every fold has every (class, source) group represented
    fold_idx: list[list[int]] = [[] for _ in range(folds)]
    for g in dev_groups:
        order = np.arange(len(g))
        rng.shuffle(order)
        for k, oi in enumerate(order):
            fold_idx[k % folds].append(g[oi])
    test_idx = sorted(test_idx)
    folded = [sorted(f) for f in fold_idx]
    out = dict(test=test_idx, folds=[dict(train=sorted(set(sum(folded, [])) - set(f)), val=sorted(f)) for f in folded])
    return out


def split_summary(recs: list[Recording], split: dict) -> str:
    lines = []
    for name, ids in [("test", split["test"])] + [(f"fold{k}", f["val"]) for k, f in enumerate(split["folds"])]:
        c = Counter(recs[i].cls for i in ids)
        s = Counter(recs[i].source for i in ids)
        lines.append(f"  {name:6s} {len(ids):3d} files  {dict(c)}  | {dict(s)}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- window helpers
def j_for_delay_ms(delay_ms: float) -> int:
    j = int(round((delay_ms - DELAY_LO_MS) / DELAY_STEP_MS))
    return int(np.clip(j, 0, NDELAY))


def valid_j(recs: list[Recording], rec_ix: np.ndarray, imp: np.ndarray, W: int, pad: float = PEAK_PAD_S):
    """Per-trigger valid delay-offset range [jmin, jmax] for a window of W samples."""
    ts = np.array([r.t_start for r in recs], np.float64)
    te = np.array([r.t_end for r in recs], np.float64)
    t0 = imp.astype(np.float64) + DELAY_LO_MS / 1000.0 - WMAX / FS
    jmin = np.ceil((ts[rec_ix] + pad - t0) * FS - (WMAX - W)).astype(np.int64)
    jmax = np.floor((te[rec_ix] - pad - t0) * FS - WMAX).astype(np.int64)
    return np.clip(jmin, 0, NDELAY), np.clip(jmax, 0, NDELAY)


def slice_context(ctx: np.ndarray, rows: np.ndarray, W: int, j: np.ndarray) -> np.ndarray:
    """(B, W+1, 6) windows from cached contexts; j is the delay offset in samples."""
    idx = (WMAX - W) + np.asarray(j)[:, None] + np.arange(W + 1)[None, :]
    return ctx[np.asarray(rows)[:, None], idx]


# ----------------------------------------------------------------------------- batching
class TapWindows:
    """Class-balanced sampler over cached trigger contexts for training."""

    def __init__(self, cache: dict, rec_ids: list[int], W: int, classes: list[str],
                 floors: list[float] = TRAIN_FLOORS, seed: int = 0, source_balance: bool = False):
        self.recs: list[Recording] = cache["meta"]["recs"]
        a = cache["arrays"]
        keep = np.isin(a["rec"], np.asarray(rec_ids, np.int32)) & np.isin(a["floor"], np.asarray(floors, np.float32))
        if "none" not in classes:
            keep &= a["y"] > 0
        rows = np.where(keep)[0]
        self.ctx = a["ctx"]
        self.rows = rows
        self.y6 = a["y"][rows].astype(np.int64)
        self.floor = a["floor"][rows]
        self.rec = a["rec"][rows]
        self.imp = a["imp"][rows]
        self.jmin, self.jmax = valid_j(self.recs, self.rec, self.imp, W)
        ok = self.jmin <= self.jmax
        self.rows, self.y6, self.floor, self.rec, self.imp, self.jmin, self.jmax = (
            self.rows[ok], self.y6[ok], self.floor[ok], self.rec[ok], self.imp[ok], self.jmin[ok], self.jmax[ok])
        # model class ids: cache y -> model class index
        self.classes = classes
        self.n_cls = len(classes)
        self.y = np.array([classes.index(CLASSES_ALL[i]) for i in self.y6], np.int64)
        self.W = W
        self.source_balance = source_balance
        self.source = np.array([self.recs[int(r)].source for r in self.rec], dtype=object)
        self.floors = [f for f in floors if np.any(np.isclose(self.floor, f))]
        self.by = {}
        self.w = {}
        for f in self.floors:
            for c in range(self.n_cls):
                ii = np.where(np.isclose(self.floor, f) & (self.y == c))[0]
                if len(ii):
                    self.by[(f, c)] = ii
                    if source_balance:
                        src = self.source[ii]
                        uniq, inv, cnt = np.unique(src, return_inverse=True, return_counts=True)
                        w = 1.0 / cnt[inv]
                        self.w[(f, c)] = w / w.sum()

    def __len__(self):
        return len(self.y)

    def sample_batch(self, n: int, rng: np.random.Generator, none_share: float = 0.35,
                     floor_balance: bool = True) -> tuple[np.ndarray, np.ndarray]:
        p = np.full(self.n_cls, (1.0 - none_share) / max(1, self.n_cls - 1))
        if "none" in self.classes:
            p[self.classes.index("none")] = none_share
        p /= p.sum()
        cnt = rng.multinomial(n, p)
        rows, js = [], []
        for c in range(self.n_cls):
            if cnt[c] == 0:
                continue
            avail = [f for f in self.floors if (f, c) in self.by]
            if not avail:
                continue
            if floor_balance:
                per = np.full(len(avail), cnt[c] // len(avail))
                per[:cnt[c] - per.sum()] += 1
            else:
                per = rng.multinomial(cnt[c], np.full(len(avail), 1 / len(avail)))
            for f, m in zip(avail, per):
                if m == 0:
                    continue
                pool = self.by[(f, c)]
                if self.source_balance:
                    pick = pool[rng.choice(len(pool), size=int(m), p=self.w[(f, c)])]
                else:
                    pick = pool[rng.integers(0, len(pool), size=int(m))]
                rows.append(pick)
                js.append(rng.integers(self.jmin[pick], self.jmax[pick] + 1))
        if not rows:
            raise RuntimeError("no training windows for this split/class set")
        rows = np.concatenate(rows)
        js = np.concatenate(js)
        perm = rng.permutation(len(rows))
        rows, js = rows[perm], js[perm]
        x = slice_context(self.ctx, self.rows[rows], self.W, js)
        return x, self.y[rows]


def eval_windows(cache: dict, rec_ids: list[int], W: int, floors: list[float],
                 delay_ms: float = 60.0, classes: Optional[list[str]] = None) -> dict:
    """All trigger windows for the given recordings/floors at one delay (for validation/test)."""
    recs: list[Recording] = cache["meta"]["recs"]
    a = cache["arrays"]
    keep = np.isin(a["rec"], np.asarray(rec_ids, np.int32)) & np.isin(a["floor"], np.asarray(floors, np.float32))
    if classes is not None and "none" not in classes:
        keep &= a["y"] > 0
    rows = np.where(keep)[0]
    j = j_for_delay_ms(delay_ms)
    jmin, jmax = valid_j(recs, a["rec"][rows], a["imp"][rows], W)
    ok = (jmin <= j) & (j <= jmax)
    rows = rows[ok]
    x = slice_context(a["ctx"], rows, W, np.full(len(rows), j))
    y6 = a["y"][rows].astype(np.int64)
    if classes is None:
        classes = CLASSES_ALL
        y = y6
    elif "none" not in classes:
        y = np.array([classes.index(CLASSES_ALL[i]) for i in y6], np.int64)
    else:
        y = np.array([classes.index(CLASSES_ALL[i]) for i in y6], np.int64)
    return dict(x=x, y=y, y6=y6, rec=a["rec"][rows], floor=a["floor"][rows],
                imp=a["imp"][rows], rows=rows, classes=classes)


def delay_windows(cache: dict, rec_ids: list[int], floors: list[float], W: int,
                  delay_ms: float = 60.0) -> dict:
    """Windows at one delay for *every* trigger of the given recordings/floors."""
    return eval_windows(cache, rec_ids, W, floors, delay_ms)
