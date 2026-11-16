#!/usr/bin/env python3
"""TapNet v10 (taps + rejects, IMU + microphone) — training pipeline.

Stages
    prep     scan Mark/recordings{2}, cache the raw windows, print the split
    screen   short CV of the ablations (fused / IMU only / mic only / without phase)
    confirm  full CV of the best two, plus the device-held-out diagnostic
    final    fit on all dev data, evaluate the untouched test set once, export for the live server
    all      prep -> screen -> confirm -> final

Everything is logged to `logs/tapnet_v10_<stage>_<timestamp>.log`.

    cd AI
    .venv/bin/python train_tapnet_v10.py --stage all --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tapnet_v10 import data as D            # noqa: E402
from tapnet_v10 import features as FEAT    # noqa: E402
from tapnet_v10 import model as M          # noqa: E402
from tapnet_v10 import export as X         # noqa: E402

CACHE = str(ROOT / "cache_v10" / "taps.npz")
LOG_DIR = ROOT / "logs"
CKPT_DIR = ROOT / "checkpoints_v10"
EXPORT_DIR = ROOT / "export_v10"
ROOTS = [str(ROOT / "Mark" / "recordings"), str(ROOT / "Mark" / "recordings2")]


# ----------------------------------------------------------------------------- logging
class Tee:
    def __init__(self, path):
        self.path = path
        self.file = open(path, "a", buffering=1, encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.stdout.fileno()


TEE = None
START = time.time()


def log(*args):
    message = " ".join(str(a) for a in args)
    if TEE is not None:
        TEE.write(message + "\n")
    else:
        print(message)


def seconds():
    return time.time() - START


def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if hasattr(obj, "__dataclass_fields__"):
        return jsonable(asdict(obj))
    return obj


def dump(obj, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(jsonable(obj), handle, indent=1)


# ----------------------------------------------------------------------------- configs
def base_config(args, **overrides):
    cfg = M.Config(epochs=args.epochs, steps=args.steps, batch=args.batch)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


SCREEN_CONFIGS = {
    "fused":             dict(),
    "fused-nophase":     dict(imu_phase=False),
    "imu-only":          dict(use_mic=False),
    "imu-only-nophase":  dict(use_mic=False, imu_phase=False),
    "mic-only":          dict(use_imu=False),
}


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, data: "M.Features", n_cls: int, classes):
    logits = M.predict(model, data)
    probabilities = torch.softmax(logits, 1).cpu().numpy()
    metrics = M.class_metrics(logits, data.y, n_cls)
    cm = confusion_matrix(metrics["truth"], metrics["prediction"], labels=range(n_cls))
    return dict(metrics=metrics, probabilities=probabilities, confusion=cm,
                y=metrics["truth"], pred=metrics["prediction"])


def threshold_table(probabilities, y, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Tap hit (correct class, p >= thr) and reject false-accept rate."""
    maxp = probabilities.max(1)
    pred = probabilities.argmax(1)
    tap = y >= D.TAP0
    reject = ~tap
    rows = []
    for threshold in thresholds:
        accepted = (pred >= D.TAP0) & (maxp >= threshold)
        hit = accepted[tap] & (pred[tap] == y[tap])
        false_accept = accepted[reject]
        rows.append(dict(threshold=float(threshold),
                         tap_hit=float(hit.mean()) if tap.any() else float("nan"),
                         tap_miss=float((~hit).mean()) if tap.any() else float("nan"),
                         reject_false_accept=float(false_accept.mean()) if reject.any() else float("nan"),
                         coverage=float(accepted.mean())))
    return rows


def report(tag, result, n_cls):
    metrics = result["metrics"]
    log(f"\n{tag}: {metrics['accuracy']:.4f} accuracy | {metrics['balanced_accuracy']:.4f} "
        f"balanced accuracy | {metrics['macro_f1']:.4f} macro-F1 | "
        f"tap {metrics['tap_accuracy']:.4f} | none {metrics['reject_accuracy']:.4f}")
    log(f"  {'class':<8}{'precision':>10}{'recall':>8}{'support':>9}")
    y = result["y"]
    for index, name in enumerate(D.CLASSES):
        support = int((y == index).sum())
        log(f"  {name:<8}{metrics['precision'][index]:>10.3f}{metrics['recall'][index]:>8.3f}"
            f"{support:>9}")
    log(f"  confusion (rows = truth):\n{np.array2string(result['confusion'], max_line_width=120)}")
    return metrics


def plot_confusion(result, path, title):
    cm = result["confusion"]
    normalised = cm / cm.sum(1, keepdims=True).clip(1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(D.CLASSES)):
        for j in range(len(D.CLASSES)):
            axes[0].text(j, i, f"{cm[i, j]}", ha="center", va="center",
                         color="w" if normalised[i, j] > 0.5 else "k", fontsize=8)
    axes[0].set_xticks(range(len(D.CLASSES)), D.CLASSES, rotation=45)
    axes[0].set_yticks(range(len(D.CLASSES)), D.CLASSES)
    axes[0].set_xlabel("predicted"); axes[0].set_ylabel("true"); axes[0].grid(False)
    axes[0].set_title(f"{title} (counts)")
    axes[1].bar(D.CLASSES, np.diag(normalised)); axes[1].set_ylim(0, 1)
    axes[1].set_title("per-class recall")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


# ----------------------------------------------------------------------------- CV
def cross_validate(cache, split, configs, device, folds, seeds, log_path=None):
    results = []
    for name, cfg in configs.items():
        log(f"\n--- {name}: imu={cfg.use_imu} mic={cfg.use_mic} phase={cfg.imu_phase} "
            f"({M.model_params(cfg) / 1e3:.0f}k params, {cfg.macs() / 1e6:.2f}M MACs) ---")
        runs = []
        for fold in folds:
            train_ids = split["folds"][fold]["train"]
            val_ids = split["folds"][fold]["val"]
            train = M.Features(cache, train_ids, device, cfg, verbose=fold == folds[0])
            val = M.Features(cache, val_ids, device, cfg, verbose=fold == folds[0])
            for seed in seeds:
                started = time.time()
                model, history, best_epoch = M.train_model(cfg, train, val, len(D.CLASSES), seed,
                                                           device, log, verbose=True)
                evaluation = evaluate(model, val, len(D.CLASSES), D.CLASSES)
                run = dict(fold=fold, seed=seed, best_epoch=best_epoch + 1,
                           metrics={k: v for k, v in evaluation["metrics"].items()
                                    if k not in ("prediction", "truth")},
                           seconds=time.time() - started)
                runs.append(run)
                log(f"    -> fold {fold} seed {seed}: best ep {run['best_epoch']} | "
                    f"bal-acc {run['metrics']['balanced_accuracy']:.4f} "
                    f"F1 {run['metrics']['macro_f1']:.4f} tap {run['metrics']['tap_accuracy']:.4f} "
                    f"none {run['metrics']['reject_accuracy']:.4f}")
        summary = dict(name=name, config=cfg,
                       bal_acc=float(np.mean([r["metrics"]["balanced_accuracy"] for r in runs])),
                       bal_acc_std=float(np.std([r["metrics"]["balanced_accuracy"] for r in runs])),
                       f1=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                       tap=float(np.mean([r["metrics"]["tap_accuracy"] for r in runs])),
                       none=float(np.mean([r["metrics"]["reject_accuracy"] for r in runs])),
                       epochs=[r["best_epoch"] for r in runs],
                       params=M.model_params(cfg), macs=cfg.macs(), runs=runs)
        results.append(summary)
        log(f"  CV {name:<18} bal-acc {summary['bal_acc']:.4f} +-{summary['bal_acc_std']:.4f} | "
            f"F1 {summary['f1']:.4f} | tap {summary['tap']:.4f} | none {summary['none']:.4f} | "
            f"best epoch {int(np.median(summary['epochs']))}")
    log("\n  summary (sorted by balanced accuracy)")
    for summary in sorted(results, key=lambda s: -s["bal_acc"]):
        log(f"    {summary['name']:<18} {summary['bal_acc']:.4f}  F1 {summary['f1']:.4f}  "
            f"tap {summary['tap']:.4f}  none {summary['none']:.4f}  "
            f"{summary['params'] / 1e3:.0f}k params  {summary['macs'] / 1e6:.2f}M MACs")
    if log_path:
        dump([{k: v for k, v in s.items() if k != "runs"} for s in results], log_path)
    return results


def device_holdout(cache, split, cfg, device):
    """Test-B: train on `recordings`, test on `recordings2` (and the reverse)."""
    arrays = cache["arrays"]
    root = arrays["root"]
    ok = arrays["ok"]
    out = {}
    for train_root, test_root in (("recordings", "recordings2"), ("recordings2", "recordings")):
        train_ids = [i for i in np.where(ok & (root == train_root))[0]
                     if i not in set(split["test"])]
        test_ids = [i for i in np.where(ok & (root == test_root))[0]
                    if i not in set(split["test"])]
        if len(train_ids) < 50 or len(test_ids) < 50:
            out[f"{train_root}->{test_root}"] = None
            continue
        train = M.Features(cache, train_ids, device, cfg)
        test = M.Features(cache, test_ids, device, cfg)
        model, _history, best_epoch = M.train_model(cfg, train, None, len(D.CLASSES), 0, device,
                                                    log, verbose=False)
        evaluation = evaluate(model, test, len(D.CLASSES), D.CLASSES)
        metrics = evaluation["metrics"]
        out[f"{train_root}->{test_root}"] = dict(
            balanced_accuracy=metrics["balanced_accuracy"], macro_f1=metrics["macro_f1"],
            tap_accuracy=metrics["tap_accuracy"], accuracy=metrics["accuracy"],
            n_test=len(test_ids), eval=evaluation)
        log(f"  device-held-out {train_root + ' -> ' + test_root}: "
            f"bal-acc {metrics['balanced_accuracy']:.4f} | F1 {metrics['macro_f1']:.4f} | "
            f"tap {metrics['tap_accuracy']:.4f} | n={len(test_ids)}")
    return out


def temporal_split(cache):
    """Train on the first 70 % of every folder (by file number) and test on the rest.

    The random split leaks a session across train and test (neighbouring files are seconds apart),
    so this is the number that predicts behaviour a day later on the same phone.
    """
    arrays = cache["arrays"]
    ok = arrays["ok"]
    names = arrays["name"]
    groups = {}
    for index in np.where(ok)[0]:
        key = "/".join(str(names[index]).split("/")[:2])
        groups.setdefault(key, []).append((int(str(names[index]).split("/")[-1]), int(index)))
    train_ids, test_ids = [], []
    for items in groups.values():
        items.sort()
        cut = int(len(items) * 0.7)
        train_ids += [i for _, i in items[:cut]]
        test_ids += [i for _, i in items[cut:]]
    return train_ids, test_ids


def run_temporal(cache, cfg, device):
    train_ids, test_ids = temporal_split(cache)
    train = M.Features(cache, train_ids, device, cfg)
    test = M.Features(cache, test_ids, device, cfg)
    model, _history, _best = M.train_model(cfg, train, None, len(D.CLASSES), 0, device, log,
                                           verbose=False)
    metrics = evaluate(model, test, len(D.CLASSES), D.CLASSES)["metrics"]
    log(f"  temporal (first 70 % of each folder -> the rest): balanced acc "
        f"{metrics['balanced_accuracy']:.4f} | F1 {metrics['macro_f1']:.4f} | "
        f"tap {metrics['tap_accuracy']:.4f} | none {metrics['reject_accuracy']:.4f} | "
        f"n_train {len(train_ids)} n_test {len(test_ids)}")
    return dict(balanced_accuracy=metrics["balanced_accuracy"], macro_f1=metrics["macro_f1"],
                tap_accuracy=metrics["tap_accuracy"], reject_accuracy=metrics["reject_accuracy"],
                n_train=len(train_ids), n_test=len(test_ids))


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="all",
                        choices=["prep", "screen", "confirm", "final", "all"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=69)
    parser.add_argument("--force-prep", action="store_true")
    parser.add_argument("--screen-folds", default="0,1")
    parser.add_argument("--screen-seeds", default="0")
    parser.add_argument("--confirm-folds", default="0,1,2,3,4")
    parser.add_argument("--confirm-seeds", default="0,1")
    parser.add_argument("--configs", default="", help="comma separated screen config names")
    parser.add_argument("--top", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="tiny smoke run")
    args = parser.parse_args()

    global TEE, START
    START = time.time()
    LOG_DIR.mkdir(exist_ok=True); CKPT_DIR.mkdir(exist_ok=True); EXPORT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"tapnet_v10_{args.stage}_{stamp}.log"
    TEE = Tee(log_path)
    sys.stdout = TEE
    sys.stderr = TEE

    if args.quick:
        args.epochs, args.steps = 10, 30
        args.screen_folds, args.screen_seeds = "0", "0"
        args.confirm_folds, args.confirm_seeds, args.top = "0", "0", 1
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    args.screen_folds = [int(v) for v in args.screen_folds.split(",") if v != ""]
    args.screen_seeds = [int(v) for v in args.screen_seeds.split(",") if v != ""]
    args.confirm_folds = [int(v) for v in args.confirm_folds.split(",") if v != ""]
    args.confirm_seeds = [int(v) for v in args.confirm_seeds.split(",") if v != ""]

    log("#" * 96)
    log(f"TapNet v10 (taps + rejects, IMU + mic) | stage {args.stage} | "
        f"{datetime.now().isoformat(timespec='seconds')}")
    log(f"torch {torch.__version__} | device {args.device} | cuda {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"epochs {args.epochs} steps {args.steps} batch {args.batch}")
    log("#" * 96)

    try:
        cache = D.prepare(ROOTS, CACHE, force=args.force_prep, verbose=True)
        split = D.make_split(cache, seed=args.seed)
        log("\nsplit (grouped by file, stratified by class x recording root):")
        log(D.split_summary(cache, split))
        log(f"\nwindow: IMU {D.IMU_PRE_MS:g} ms before .. {D.IMU_POST_MS:g} ms after the impact "
            f"({D.IMU_N} samples @ {D.FS} Hz); mic {D.MIC_POST_MS:g} ms after the impact "
            f"({D.MIC_N} samples @ {D.MIC_RATE} Hz)")
        log(f"features: IMU {FEAT.IMU_T}x{FEAT.IMU_DIM}, mic {FEAT.MIC_T}x{FEAT.MIC_DIM} "
            f"(mic normalisation: {FEAT.MIC_NORM})")

        if args.stage == "prep":
            log("\nprep done.")
            return

        names = [n.strip() for n in args.configs.split(",") if n.strip()] or list(SCREEN_CONFIGS)
        screen_cfgs = {name: base_config(args, **SCREEN_CONFIGS[name]) for name in names}

        if args.stage in ("screen", "all"):
            log("\n" + "=" * 96)
            log(f"SCREEN: {len(screen_cfgs)} configs x folds {args.screen_folds} "
                f"x seeds {args.screen_seeds}")
            log("=" * 96)
            screen = cross_validate(cache, split, screen_cfgs, args.device,
                                    args.screen_folds, args.screen_seeds,
                                    str(LOG_DIR / f"v10_screen_{stamp}.json"))
            if args.stage == "screen":
                log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
                return
            best_names = [s["name"] for s in sorted(screen, key=lambda s: -s["bal_acc"])][:args.top]
        else:
            screen = None
            best_names = names[:args.top]

        if args.stage in ("confirm", "all"):
            confirm_cfgs = {name: screen_cfgs[name] for name in best_names}
            log("\n" + "=" * 96)
            log(f"CONFIRM: {list(confirm_cfgs)} x folds {args.confirm_folds} "
                f"x seeds {args.confirm_seeds}")
            log("=" * 96)
            confirmed = cross_validate(cache, split, confirm_cfgs, args.device,
                                       args.confirm_folds, args.confirm_seeds,
                                       str(LOG_DIR / f"v10_confirm_{stamp}.json"))
            confirmed.sort(key=lambda s: -s["bal_acc"])
            dump([{k: v for k, v in s.items() if k != "runs"} for s in confirmed],
                 str(LOG_DIR / "v10_confirmed_latest.json"))

            log("\ndevice-held-out diagnostic (Test-B; train and test never share a root):")
            best_cfg = confirmed[0]["config"]
            holdout = device_holdout(cache, split, best_cfg, args.device)
            dump({k: (v["balanced_accuracy"] if v else None) for k, v in holdout.items()},
                 str(LOG_DIR / f"v10_holdout_{stamp}.json"))
            log("\ntemporal-split diagnostic (same phone, later files):")
            run_temporal(cache, best_cfg, args.device)
            if args.stage == "confirm":
                log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
                return
        else:
            confirmed = [dict(name=best_names[0], config=screen_cfgs[best_names[0]],
                              epochs=[args.epochs])]

        # ---------------- final fit
        best = confirmed[0]
        cfg = best["config"]
        epochs = int(np.median([max(5, int(e)) for e in best.get("epochs", [args.epochs])]))
        cfg.epochs = epochs
        log("\n" + "=" * 96)
        log(f"FINAL: {best['name']} on {len(split['dev'])} dev files for {epochs} epochs "
            f"(seed {args.seed}); the {len(split['test'])} test files stay unseen")
        log("=" * 96)

        train = M.Features(cache, split["dev"], args.device, cfg, verbose=True)
        model, history, _ = M.train_model(cfg, train, None, len(D.CLASSES), args.seed,
                                          args.device, log, verbose=True)

        torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()},
                        config=cfg, classes=list(D.CLASSES), epochs=epochs, seed=args.seed,
                        history=history),
                   CKPT_DIR / "final_taps.pt")
        test = M.Features(cache, split["test"], args.device, cfg, verbose=True)
        result = evaluate(model, test, len(D.CLASSES), D.CLASSES)
        metrics = report("TEST", result, len(D.CLASSES))
        plot = LOG_DIR / f"v10_confusion_test_{stamp}.png"
        plot_confusion(result, str(plot), "v10 test")
        table = threshold_table(result["probabilities"], result["y"])
        log("\n  operating table on test (tap_hit = correct class and p >= threshold; "
            "reject_false_accept = `none` dump accepted as a tap):")
        log(f"    {'thr':>5}{'tap_hit':>9}{'tap_miss':>9}{'none_FA':>9}{'coverage':>9}")
        for row in table:
            log(f"    {row['threshold']:>5.2f}{row['tap_hit']:>9.3f}{row['tap_miss']:>9.3f}"
                f"{row['reject_false_accept']:>9.3f}{row['coverage']:>9.3f}")

        # per-root accuracy on test
        arrays = cache["arrays"]
        test_root = arrays["root"][split["test"]]
        per_root = {}
        for root_name in sorted(set(test_root)):
            mask = test_root == root_name
            per_root[root_name] = dict(
                n=int(mask.sum()),
                accuracy=float((result["pred"][mask] == result["y"][mask]).mean()),
                balanced_accuracy=float(np.nanmean(
                    [float((result["pred"][mask][result["y"][mask] == c] == c).mean())
                     for c in range(len(D.CLASSES))
                     if (result["y"][mask] == c).any()])))
        log(f"\n  per recording root on test: {per_root}")

        # ---------------- export
        with torch.no_grad():
            reference = torch.softmax(M.predict(model, test), 1).cpu().numpy()
        parity_pool = min(64, test.n)
        index = torch.arange(parity_pool)
        imu_feat, mic_feat, _ = test.batch(index)
        export_metrics = {k: v for k, v in metrics.items() if k not in ("prediction", "truth")}
        info = X.save(model, str(EXPORT_DIR / "tapnet_v10_taps.npz"),
                      str(EXPORT_DIR / "tapnet_v10_taps.json"), D.CLASSES,
                      extra=dict(metrics=dict(test=export_metrics, per_root=per_root,
                                              operating=table,
                                              cv=best.get("bal_acc"),
                                              cv_name=best["name"]),
                                 training=dict(dev_files=len(split["dev"]),
                                               test_files=len(split["test"]),
                                               epochs=epochs, seed=args.seed,
                                               roots=[Path(r).name for r in ROOTS])),
                      parity_inputs=(imu_feat.cpu().numpy(), mic_feat.cpu().numpy(),
                                     reference[:parity_pool]))
        log(f"\n  exported {EXPORT_DIR / 'tapnet_v10_taps.npz'} "
            f"({os.path.getsize(EXPORT_DIR / 'tapnet_v10_taps.npz') / 1e3:.0f} kB), "
            f"torch<->numpy parity {info['parity']:.2e}")
        dump(dict(metrics=metrics, per_root=per_root, operating=table,
                  cv=best.get("bal_acc"), history=history),
             str(LOG_DIR / f"v10_final_{stamp}.json"))
        log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
    except Exception:
        log("\n" + "!" * 96)
        log(traceback.format_exc())
        log(f"FAILED after {seconds():.1f}s | log: {log_path}")
        raise
    finally:
        if TEE is not None:
            TEE.flush()


if __name__ == "__main__":
    main()
