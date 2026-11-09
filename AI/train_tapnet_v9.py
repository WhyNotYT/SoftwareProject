#!/usr/bin/env python3
"""TapNet v9 - peak-gated 400 Hz hybrid MLP+BiGRU tap classifier.

Everything is logged to AI/logs/tapnet_v9_<stage>_<timestamp>.log.

Typical run (GPU):
    cd AI
    .venv/bin/python train_tapnet_v9.py --stage all --device cuda

Stages
    prep     scan recordings, run the PeakDetector port, build the context cache, split
    screen   short CV of several architectures (3 folds, 1 seed)
    confirm  full CV of the best architectures + OOF operating point selection
    final    train on train+val, evaluate the untouched test set, export tapnet.bytes
    all      prep -> screen -> confirm -> final

The data, split and model protocol are described in tapnet_v9/data.py,
tapnet_v9/model.py and tapnet_v9/export.py.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
import traceback
from datetime import datetime

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from tapnet_v9 import data as D            # noqa: E402
from tapnet_v9 import model as M           # noqa: E402
from tapnet_v9 import export as X          # noqa: E402

CACHE = os.path.join(ROOT, "cache_v9", "recordings_fs400.npz")
LOG_DIR = os.path.join(ROOT, "logs")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
EXPORT_DIR = os.path.join(ROOT, "export")
UNITY_RES = os.path.abspath(os.path.join(ROOT, "..", "Assets", "Resources"))


# ----------------------------------------------------------------------------- logging
class Tee:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "a", buffering=1, encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.stdout.fileno()


_tee: Tee | None = None
_t0 = time.time()


def log(*args):
    msg = " ".join(str(a) for a in args)
    if _tee is not None:
        _tee.write(msg + "\n")
    else:
        print(msg)


def secs():
    return time.time() - _t0


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


# ----------------------------------------------------------------------------- configs
def base_cfg(args, **over):
    c = dict(
        win_s=0.30, h_gru=48, h_mlp=128, pool=2, h_head=128, attn=32, bidir=True,
        use_raw=True, use_gru=True, use_mlp=True, drop=0.3, drop_head=0.2,
        none_share=0.35, gain=(0.5, 1.60), p_tilt=0.5, tilt_deg=5.0, noise_scale=1.0, aug=True,
        ls=0.05, ema=0.995, lr_adam=2e-3, lr_muon=0.02, wd=0.05,
        epochs=args.epochs, steps=args.steps, batch=args.batch,
        train_floors=list(D.TRAIN_FLOORS), val_floors=[200.0, 300.0], delay_ms=60.0,
    )
    c.update(over)
    return c


def screen_configs(args):
    if args.configs:
        names = [s.strip() for s in args.configs.split(",") if s.strip()]
    else:
        names = ["hybrid-h48-m128-p2-w30", "hybrid-h64-m192-p2-w30",
                 "hybrid-h48-m128-p2-w40", "hybrid-h48-m64-p4-w40",
                 "hybrid-h48-m128-p2-w30-n20", "hybrid-h48-m128-p2-w30-src",
                 "no-none-hybrid-h48-m128-w30"]
    allc = {
        "hybrid-h48-m128-p2-w30": dict(),
        "hybrid-h64-m192-p2-w30": dict(h_gru=64, h_mlp=192),
        "hybrid-h48-m128-p2-w40": dict(win_s=0.40),
        "hybrid-h48-m64-p4-w40": dict(win_s=0.40, h_mlp=64, pool=4),
        "hybrid-h48-m128-p2-w25": dict(win_s=0.25),
        "hybrid-h48-m128-p2-w30-n20": dict(none_share=0.20),
        "hybrid-h48-m128-p2-w30-src": dict(source_balance=True),
        "h48-m64-p4-w40-src": dict(win_s=0.40, h_mlp=64, pool=4, source_balance=True),
        "h48-m64-p4-w30-src": dict(win_s=0.30, h_mlp=64, pool=4, source_balance=True),
        "h48-m128-p4-w40-src": dict(win_s=0.40, h_mlp=128, pool=4, source_balance=True),
        "h48-m64-p2-w30-src": dict(win_s=0.30, h_mlp=64, pool=2, source_balance=True),
        "h48-m64-p4-w40-src-diff": dict(win_s=0.40, h_mlp=64, pool=4, source_balance=True, use_raw=False),
        "hybrid-h48-m128-p2-w30-n50": dict(none_share=0.50),
        "bigru-h64-w30": dict(h_gru=64, use_mlp=False),
        "mlp-h192-w30": dict(use_gru=False, h_mlp=192, pool=2),
        "no-none-hybrid-h48-m128-w30": dict(classes=D.TAP_CLASSES, none_share=0.0),
        "no-none-hybrid-h64-m192-w40": dict(classes=D.TAP_CLASSES, none_share=0.0, win_s=0.40, h_gru=64, h_mlp=192),
    }
    out = []
    for n in names:
        if n not in allc:
            raise SystemExit(f"unknown config {n}; known: {sorted(allc)}")
        c = base_cfg(args, **allc[n])
        c["name"] = n
        out.append(c)
    return out


def fill_model_info(cfg, classes):
    W = int(round(cfg["win_s"] * D.FS))
    m = M.build_model(cfg, W, classes, "cpu")
    cfg["params"] = sum(p.numel() for p in m.parameters())
    cfg["macs"] = int(M.model_macs(cfg, W, len(classes)))
    return cfg


# ----------------------------------------------------------------------------- data
def ensure_data(args):
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(EXPORT_DIR, exist_ok=True)
    cache = D.prepare(ROOT, CACHE, force=args.force_prep, verbose=True)
    recs = cache["meta"]["recs"]
    split = D.make_split(recs, seed=args.seed, test_frac=args.test_frac, folds=5)
    log("\nunique recordings:", len(recs), dict((c, sum(r.cls == c for r in recs)) for c in D.CLASSES_ALL))
    log("native rates: accel median %.0f Hz, gyro median %.0f Hz | model grid %d Hz" % (
        np.median([r.rate_acc for r in recs]), np.median([r.rate_gyr for r in recs]), D.FS))
    log("sources:", dict((s, sum(r.source == s for r in recs)) for s in sorted({r.source for r in recs})))
    log("split (grouped by file, stratified by class x source):\n" + D.split_summary(recs, split))
    log("total recording time: %.1f min" % (sum(r.dur for r in recs) / 60))
    return cache, split


# ----------------------------------------------------------------------------- screening
def run_screen(args, cache, split, cfgs):
    log("\n" + "=" * 100)
    log("SCREEN: %d configs x %d folds x %d seed(s)" % (len(cfgs), len(args.screen_folds), len(args.screen_seeds)))
    log("=" * 100)
    results = []
    for cfg in cfgs:
        classes = cfg.get("classes", D.CLASSES_ALL)
        fill_model_info(cfg, classes)
        log(f"\n--- {cfg['name']}  ({cfg['params']/1e3:.0f}k params, {cfg['macs']/1e6:.2f}M MACs, W={int(round(cfg['win_s']*D.FS))}) ---")
        t = time.time()
        cv = M.cross_validate(cache, split, cfg, classes, args.device, log,
                              folds=args.screen_folds, seeds=args.screen_seeds,
                              val_floors=cfg["val_floors"], verbose=True)
        s = M.summarize_cv(cv, classes)
        s["sec"] = time.time() - t
        results.append(s)
        log(f"  SCREEN {cfg['name']:30s} macro-F1 {s['f1']:.4f}+-{s['f1_std']:.4f}  "
            f"bal-acc {s['bal']:.4f}  recall {s['recall']}  ({s['sec']:.0f}s)")
    log("\n" + "-" * 100)
    log("SCREEN SUMMARY (sorted by val macro-F1)")
    for s in sorted(results, key=lambda q: -q["f1"]):
        log(f"  {s['name']:30s} F1 {s['f1']:.4f} bal {s['bal']:.4f} recall {s['recall']}  "
            f"params {s['params']/1e3:.0f}k  {s['sec']:.0f}s")
    jdump(results, os.path.join(LOG_DIR, f"screen_{datetime.now():%Y%m%d_%H%M%S}.json"))
    return results


# ----------------------------------------------------------------------------- confirm
def aggregate_tables(parts):
    """parts: list of {floor: dict(arrays)} from different folds -> one dict with concatenated arrays."""
    allf = sorted({f for p in parts for f in p})
    out = {}
    for f in allf:
        ps = [p[f] for p in parts if f in p]
        out[f] = {k: np.concatenate([p[k] for p in ps]) for k in ps[0]}
    return out


def run_confirm(args, cache, split, cfgs):
    recs = cache["meta"]["recs"]
    evaluated_ids = sorted(set(sum([split["folds"][fi]["val"] for fi in args.confirm_folds], [])))
    floors = list(D.FLOORS)
    thrs = np.round(np.arange(0.20, 0.951, 0.025), 3)
    log("\n" + "=" * 100)
    log("CONFIRM: %d configs x 5 folds x %d seed(s); operating point picked on out-of-fold predictions"
        % (len(cfgs), len(args.confirm_seeds)))
    log("=" * 100)
    out = []
    for cfg in cfgs:
        classes = cfg.get("classes", D.CLASSES_ALL)
        fill_model_info(cfg, classes)
        W = int(round(cfg["win_s"] * D.FS))
        log(f"\n--- {cfg['name']}  ({cfg['params']/1e3:.0f}k params, {cfg['macs']/1e6:.2f}M MACs, "
            f"W={W}, classes={classes}) ---")
        runs, tables_by_seed = [], {}
        for fi in args.confirm_folds:
            tr_ids, va_ids = split["folds"][fi]["train"], split["folds"][fi]["val"]
            for seed in args.confirm_seeds:
                ck = os.path.join(CKPT_DIR, f"confirm_{cfg['name']}_f{fi}_s{seed}.pt")
                if os.path.exists(ck) and args.resume:
                    z = torch.load(ck, map_location="cpu", weights_only=False)
                    log(f"  fold {fi} seed {seed}: reusing {os.path.basename(ck)}")
                    runs.append(z["run"])
                    tables_by_seed.setdefault(seed, []).append(z["tables"])
                    continue
                trainset = D.TapWindows(cache, tr_ids, W, classes, cfg["train_floors"], seed=fi,
                                        source_balance=cfg.get("source_balance", False))
                val = D.eval_windows(cache, va_ids, W, cfg["val_floors"], 60.0, classes)
                val_t = dict(x=torch.from_numpy(np.ascontiguousarray(val["x"])).to(args.device),
                             y=torch.from_numpy(val["y"]).to(args.device))
                log(f"  fold {fi} seed {seed}: train triggers {len(trainset)}, val windows {len(val['y'])}")
                t = time.time()
                model, hist, best_ep = M.train_model(cfg, trainset, val_t, classes, seed, args.device, log, True)
                lg = M.predict_logits(model, val_t["x"])
                cm = M.class_metrics(lg, val_t["y"], len(classes))
                run = dict(fold=fi, seed=seed, metrics=cm, best_epoch=best_ep + 1, hist=hist,
                           n_train=len(trainset), n_val=len(val["y"]), sec=time.time() - t)
                tabs = M.event_tables(model, cache, va_ids, W, classes, floors, cfg["delay_ms"], args.device)
                torch.save(dict(run=run, tables=tabs, cfg=cfg, classes=classes, W=W,
                                state={k: v.cpu() for k, v in model.state_dict().items()}),
                           ck, pickle_protocol=4)
                runs.append(run)
                tables_by_seed.setdefault(seed, []).append(tabs)
                log(f"    -> best ep {run['best_epoch']} | val macro-F1 {cm['macro_f1']:.3f} "
                    f"bal-acc {cm['bal_acc']:.3f} | recall {[round(x,2) for x in cm['recall']]} | {run['sec']:.0f}s")
        cv = dict(runs=runs, cfg=cfg, classes=classes, W=W)
        s = M.summarize_cv(cv, classes)
        # out-of-fold operating point: one prediction per dev file, so use one seed's complete fold set
        best_seed = max(args.confirm_seeds, key=lambda sd: float(np.mean(
            [r["metrics"]["bal_acc"] for r in runs if r["seed"] == sd])))
        tabs = aggregate_tables(tables_by_seed[best_seed])
        op = M.pick_operating_point(tabs, recs, evaluated_ids, classes, floors, thrs,
                                    max_fa=args.max_fa, lam=args.lam)
        s["operating_point"] = op
        s["oof_hit"] = op["hit"]
        s["oof_fa"] = op["fa"]
        s["oof_seed"] = best_seed
        out.append(dict(summary=s, cfg=cfg, classes=classes, W=W, tables=tabs))
        log(f"  CONFIRM {cfg['name']:30s} macro-F1 {s['f1']:.4f} bal-acc {s['bal']:.4f} "
            f"recall {s['recall']} | OOF op (seed {best_seed}): floor {op['floor']:.0f}, thr {op['thr']:.3f} -> "
            f"hit {op['hit']:.3f}, false {op['fa']:.2f}/min")
    jdump([{k: v for k, v in o.items() if k != "tables"} for o in out],
          os.path.join(LOG_DIR, f"confirm_{datetime.now():%Y%m%d_%H%M%S}.json"))
    return out


# ----------------------------------------------------------------------------- evaluation helpers
def window_report(model, cache, ids, W, classes, floors, device, tag, plot_path=None):
    ev = D.eval_windows(cache, ids, W, floors, 60.0, classes)
    if len(ev["y"]) == 0:
        return None
    x = torch.from_numpy(np.ascontiguousarray(ev["x"])).to(device)
    lg = M.predict_logits(model, x)
    pred = lg.argmax(1).cpu().numpy()
    y = ev["y"]
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    log(f"\nwindow level ({tag}, delay 60 ms, floors {floors}, {len(y)} windows):")
    log(classification_report(y, pred, labels=range(len(classes)), target_names=classes, zero_division=0))
    if plot_path:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax[0].text(j, i, f"{cm[i,j]}", ha="center", va="center",
                           color="w" if cmn[i, j] > .5 else "k", fontsize=8)
        ax[0].set_xticks(range(len(classes)), classes, rotation=45)
        ax[0].set_yticks(range(len(classes)), classes)
        ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true"); ax[0].grid(False)
        ax[0].set_title(f"{tag} confusion (windows)")
        ax[1].bar(classes, np.diag(cmn)); ax[1].set_ylim(0, 1); ax[1].set_title("per-class recall")
        plt.tight_layout(); plt.savefig(plot_path, dpi=120); plt.close()
    return dict(cm=cm, report=classification_report(y, pred, labels=range(len(classes)),
                                                    target_names=classes, output_dict=True, zero_division=0))


def per_source(recs, rec_ids, hit_map):
    out = {}
    for src in sorted({recs[i].source for i in rec_ids}):
        tap = [i for i in rec_ids if recs[i].source == src and recs[i].is_tap]
        hit = [hit_map[i] for i in tap if i in hit_map]
        out[src] = dict(files=len([i for i in rec_ids if recs[i].source == src]), taps=len(tap),
                        hit=float(np.mean(hit)) if hit else float("nan"))
    return out


def light_groups(recs):
    tap = [r for r in recs if r.is_tap and np.isfinite(r.ratio)]
    q1, q2 = np.quantile([r.ratio for r in tap], [1 / 3, 2 / 3])
    def g(r):
        return 0 if r.ratio <= q1 else (1 if r.ratio <= q2 else 2)
    return g, (float(q1), float(q2))


def evaluate_final(args, cache, split, model, cfg, classes, W, op, tag="TEST"):
    recs = cache["meta"]["recs"]
    ids = split["test"]
    floors = list(D.FLOORS)
    thrs = np.round(np.arange(0.20, 0.951, 0.025), 3)
    tabs = M.event_tables(model, cache, ids, W, classes, floors, cfg["delay_ms"], args.device)
    # detector ceiling: share of tap files with any trigger within 80 ms at each floor
    log(f"\ndetector ceiling on {tag} (share of tap files where the detector fires within 80 ms):")
    for f in floors:
        n = hit = 0
        for i in ids:
            r = recs[i]
            if not r.is_tap:
                continue
            n += 1
            hit += int(r.tp is not None and any(abs(x - r.tp) <= D.ON_TAP_S
                                                for x in cache_trigs(cache, i, f)))
        log(f"  floor {f:6.0f}: {hit}/{n} = {hit/max(n,1):.3f}")
    s = M.event_score(tabs, recs, ids, classes, op["floor"], op["thr"])
    log(f"\n{tag} end to end at selected operating point (floor {op['floor']:.0f}, model thr {op['thr']:.3f}): "
        f"hit {s['hit']:.3f} ({s['n_tap']} tap files), false/wrong {s['false_per_min']:.2f}/min")
    g, qs = light_groups(recs)
    hit_map = {int(i): bool(h) for i, h in zip(s["flag_recs"], s["flags"])}
    tap_ids = sorted([i for i in ids if recs[i].is_tap])
    groups = {0: [], 1: [], 2: []}
    for i in tap_ids:
        groups[g(recs[i])].append(i)
    group_hits = {}
    for k, name in [(0, "light"), (1, "medium"), (2, "hard")]:
        vals = [hit_map[i] for i in groups[k] if i in hit_map]
        group_hits[name] = float(np.mean(vals)) if vals else float("nan")
        log(f"  {name:6s} taps ({len(groups[k])} files): hit {group_hits[name]:.3f}")
    src = per_source(recs, ids, hit_map)
    log("  per source:", {k: f"{v['hit']:.3f} ({v['taps']} taps)" for k, v in src.items()})
    log(f"\n{tag} operating table (hit / false per min), floors x model threshold:")
    rows = M.operating_table(tabs, recs, ids, classes, floors, thrs)
    show_thr = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    by = {(r["floor"], round(r["thr"], 3)): r for r in rows}
    head = "  floor | " + " | ".join(f"thr {t:.2f}" for t in show_thr)
    log(head)
    for f in floors:
        cells = []
        for t in show_thr:
            r = by.get((float(f), round(float(t), 3)))
            cells.append(f"{r['hit']:.2f}/{r['fa']:.1f}" if r else "   -   ")
        log(f"  {f:6.0f} | " + " | ".join(cells))
    # delay curve at the selected floor
    dl = []
    for dms in [20, 40, 60, 80, 100]:
        tabs_d = M.event_tables(model, cache, ids, W, classes, [op["floor"]], dms, args.device)
        sd = M.event_score(tabs_d, recs, ids, classes, op["floor"], op["thr"])
        dl.append((dms, sd["hit"], sd["false_per_min"]))
    log(f"\n{tag} delay curve at floor {op['floor']:.0f}, thr {op['thr']:.3f}: " +
        ", ".join(f"{d}ms {h:.3f}/{f:.2f}" for d, h, f in dl))
    wr = window_report(model, cache, ids, W, classes, [200.0, 300.0], args.device, tag,
                       os.path.join(LOG_DIR, f"confusion_{tag.lower()}_{datetime.now():%Y%m%d_%H%M%S}.png"))
    out = dict(hit=s["hit"], false_per_min=s["false_per_min"], n_tap=s["n_tap"],
               light_groups=group_hits, light_quantiles=qs, per_source=src,
               operating_point=op, delay_curve=dl, window=wr)
    jdump(out, os.path.join(LOG_DIR, f"test_{datetime.now():%Y%m%d_%H%M%S}.json"))
    return out, tabs


_TRIG_CACHE = {}


def cache_trigs(cache, rec_id, floor):
    """Triggers of one recording at one floor, rebuilt from the cached contexts."""
    key = (rec_id, float(floor))
    if key not in _TRIG_CACHE:
        a = cache["arrays"]
        m = (a["rec"] == rec_id) & np.isclose(a["floor"], floor)
        _TRIG_CACHE[key] = np.sort(a["imp"][m])
    return _TRIG_CACHE[key]


# ----------------------------------------------------------------------------- final fit / export
def run_final(args, cache, split, confirmed, classes=None):
    recs = cache["meta"]["recs"]
    if classes is None:
        classes = confirmed[0]["classes"]
    cfg = dict(confirmed[0]["cfg"])
    W = int(round(cfg["win_s"] * D.FS))
    s = confirmed[0]["summary"]
    dev_ids = sorted(set(sum([f["train"] + f["val"] for f in split["folds"]], [])))
    eps = s.get("epochs") or [args.epochs]
    epochs = int(np.median([max(5, int(e)) for e in eps]))
    op = s["operating_point"]
    seed = int(s.get("oof_seed", args.seed))
    log(f"\nFINAL: train on the whole dev set ({len(dev_ids)} files) for {epochs} epochs, seed {seed} (no val)")
    cfg["epochs"] = epochs
    trainset = D.TapWindows(cache, dev_ids, W, classes, cfg["train_floors"], seed=seed,
                            source_balance=cfg.get("source_balance", False))
    model, hist, _ = M.train_model(cfg, trainset, None, classes, seed, args.device, log, True)
    ck = os.path.join(CKPT_DIR, "final.pt")
    torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, cfg=cfg, classes=classes, W=W,
                    operating_point=op, hist=hist, summary=s), ck)
    log(f"saved {ck}")
    args.device = args.device
    res, tabs = evaluate_final(args, cache, split, model, cfg, classes, W, op, tag="TEST")
    # export
    parity_ids = split["folds"][0]["val"]
    ev = D.eval_windows(cache, parity_ids, W, [200.0, 300.0], cfg["delay_ms"], classes)
    parity_x = ev["x"][:64]
    bytes_path = os.path.join(EXPORT_DIR, "tapnet.bytes")
    meta_path = os.path.join(EXPORT_DIR, "tapnet_meta.json")
    parity_path = os.path.join(EXPORT_DIR, "parity_vector.json")
    peak_floor = float(min(cfg["train_floors"]))
    info = X.export_bytes(model, cfg, classes, W, op["floor"], peak_floor, op["thr"], bytes_path,
                          parity_path, parity_x)
    metrics = dict(params=cfg["params"], macs=cfg["macs"],
                   training=dict(recordings=len(recs), dev_files=len(dev_ids), test_files=len(split["test"]),
                                 epochs=epochs, w=W, fs=D.FS, cv_macro_f1=s["f1"], cv_bal_acc=s["bal"],
                                 test_hit=res["hit"], test_false_per_min=res["false_per_min"],
                                 light_groups=res["light_groups"], operating_point=op))
    X.export_meta(meta_path, classes, cfg, W, op["floor"], peak_floor, op["thr"], metrics, info)
    log(f"exported {bytes_path} ({info['size']/1024:.1f} KiB), parity max |torch-numpy| = {info.get('parity_max_abs', -1):.2e}")
    log(f"Unity: peakThreshold {op['floor']:.0f}, modelThreshold {op['thr']:.3f}, delay {cfg['delay_ms']:.0f} ms")
    if args.unity:
        for src, dst in ((bytes_path, os.path.join(UNITY_RES, "tapnet.bytes")),
                         (meta_path, os.path.join(UNITY_RES, "tapnet_meta.json")),
                         (parity_path, os.path.join(UNITY_RES, "parity_vector.json"))):
            shutil.copyfile(src, dst)
            log("copied", dst)
    summary = dict(cfg=cfg, classes=classes, W=W, operating_point=op, test=res, export=info,
                   cv=s, hist={k: v for k, v in hist.items()})
    jdump(summary, os.path.join(LOG_DIR, f"final_{datetime.now():%Y%m%d_%H%M%S}.json"))
    return summary


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["prep", "screen", "confirm", "final", "all"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=69)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--force-prep", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--configs", default="")
    ap.add_argument("--screen-folds", default="0,1")
    ap.add_argument("--screen-seeds", default="0")
    ap.add_argument("--confirm-seeds", default="0,1")
    ap.add_argument("--confirm-folds", default="0,1,2,3,4")
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--max-fa", type=float, default=3.0, help="allowed accepted false fires/min when picking thresholds")
    ap.add_argument("--lam", type=float, default=0.03, help="hit - lam*false_per_min in operating point score")
    ap.add_argument("--unity", action="store_true", help="copy exported model into Assets/Resources")
    ap.add_argument("--quick", action="store_true", help="tiny smoke run (1 fold, 8 epochs)")
    args = ap.parse_args()

    global _tee, _t0
    _t0 = time.time()
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"tapnet_v9_{args.stage}_{stamp}.log")
    _tee = Tee(log_path)
    sys.stdout = _tee
    sys.stderr = _tee

    if args.quick:
        args.epochs, args.steps, args.screen_folds, args.screen_seeds = 8, 20, "0", "0"
        args.confirm_seeds, args.confirm_folds, args.top = "0", "0", 1
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    if args.device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    args.screen_folds = [int(x) for x in args.screen_folds.split(",") if x != ""]
    args.screen_seeds = [int(x) for x in args.screen_seeds.split(",") if x != ""]
    args.confirm_seeds = [int(x) for x in args.confirm_seeds.split(",") if x != ""]
    args.confirm_folds = [int(x) for x in args.confirm_folds.split(",") if x != ""]

    log("#" * 100)
    log(f"TapNet v9 | stage {args.stage} | {datetime.now().isoformat(timespec='seconds')}")
    log(f"torch {torch.__version__} | device {args.device} | cuda available {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)} | {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    log(f"root {ROOT}")
    log(f"epochs {args.epochs} steps {args.steps} batch {args.batch} | test_frac {args.test_frac}")
    log("#" * 100)

    try:
        cache, split = ensure_data(args)
        if args.stage == "prep":
            log("\nprep done.")
            return
        if args.stage in ("screen", "all"):
            cfgs = screen_configs(args)
            res = run_screen(args, cache, split, cfgs)
            if args.quick:
                # pick the first (or best) config and go straight to final
                best = max(res, key=lambda q: q["f1"])["name"]
                args.configs = best
        if args.stage in ("confirm", "all"):
            conf_cfgs = screen_configs(args) if args.configs else None
            if conf_cfgs is None:
                # re-run the two best screening configs
                screen_json = sorted([p for p in os.listdir(LOG_DIR) if p.startswith("screen_")])[-1]
                with open(os.path.join(LOG_DIR, screen_json)) as f:
                    sr = json.load(f)
                names = [x["name"] for x in sorted([q for q in sr if not q.get("cfg", {}).get("ablation")],
                                                   key=lambda q: -q["f1"])[:args.top]]
                args.configs = ",".join(names)
                conf_cfgs = screen_configs(args)
            confirmed = run_confirm(args, cache, split, conf_cfgs)
            if args.stage == "all" or args.stage == "confirm":
                confirmed = sorted(confirmed, key=lambda q: -q["summary"]["f1"])
            jdump([{k: v for k, v in c.items() if k != "tables"} for c in confirmed],
                  os.path.join(LOG_DIR, "confirmed_latest.json"))
        if args.stage in ("final", "all"):
            with open(os.path.join(LOG_DIR, "confirmed_latest.json")) as f:
                conf_read = json.load(f)
            # rebuild full confirm objects with tables for the best config
            best_name = conf_read[0]["summary"]["name"]
            # find cfg among screen_configs space
            all_names = list(dict((c["name"], c) for c in screen_configs(args)).keys())
            cfgs = dict((c["name"], c) for c in screen_configs(args))
            cfg = cfgs[best_name]
            classes = cfg.get("classes", D.CLASSES_ALL)
            fill_model_info(cfg, classes)
            # re-create the confirm object shape used by run_final (tables not needed)
            best_summary = conf_read[0]["summary"]
            confirmed = [dict(summary=best_summary, cfg=cfg, classes=classes)]
            run_final(args, cache, split, confirmed, classes)
        log(f"\nDONE in {secs():.1f}s | log: {log_path}")
    except Exception:
        log("\n" + "!" * 100)
        log(traceback.format_exc())
        log(f"FAILED after {secs():.1f}s | log: {log_path}")
        raise
    finally:
        if _tee is not None:
            _tee.flush()


if __name__ == "__main__":
    main()
