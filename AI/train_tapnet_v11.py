#!/usr/bin/env python3
"""TapNet v11 (IMU-only taps + reject) — training pipeline.

Stages
    prep     scan the old continuous recordings and the new dumps, cache the 41-sample IMU windows
    screen   short CV of the MLP size / GRU-only variants
    confirm  full CV of the best two + cross-source diagnostics (old recordings vs new dumps)
    final    fit on all dev data, evaluate the untouched test set once, export for the server

    cd AI
    .venv/bin/python train_tapnet_v11.py --stage all --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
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
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tapnet_v11 import data as D            # noqa: E402
from tapnet_v11 import model as M           # noqa: E402
from tapnet_v11 import export as X          # noqa: E402

CACHE = str(ROOT / "cache_v11" / "v11.npz")
LOG_DIR = ROOT / "logs"
CKPT_DIR = ROOT / "checkpoints_v11"
EXPORT_DIR = ROOT / "export_v11"


class Tee:
    def __init__(self, path):
        self.file = open(path, "a", buffering=1, encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text); self.file.write(text)

    def flush(self):
        self.stdout.flush(); self.file.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.stdout.fileno()


TEE = None
START = time.time()


def log(*args):
    message = " ".join(str(a) for a in args)
    (TEE.write(message + "\n") if TEE is not None else print(message))


def seconds():
    return time.time() - START


def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if hasattr(obj, "__dataclass_fields__"):
        return jsonable(asdict(obj))
    return obj


def dump(obj, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(jsonable(obj), handle, indent=1)


def evaluate(model, data: M.Data, n_cls=6):
    with torch.no_grad():
        logits = M.predict(model, data)
    metrics = M.class_metrics(logits, data.y, n_cls)
    if torch.is_tensor(logits):
        probabilities = torch.softmax(logits, 1).cpu().numpy()
    return dict(metrics=metrics, probabilities=probabilities,
                confusion=confusion_matrix(metrics["truth"], metrics["prediction"],
                                           labels=range(n_cls)))


def report(tag, result, extra=""):
    metrics = result["metrics"]
    log(f"\n{tag}: {metrics['accuracy']:.4f} accuracy | {metrics['balanced_accuracy']:.4f} "
        f"balanced | {metrics['macro_f1']:.4f} macro-F1 | tap {metrics['tap_accuracy']:.4f} | "
        f"none {metrics['reject_accuracy']:.4f} {extra}")
    log(f"  {'class':<8}{'precision':>10}{'recall':>8}{'support':>9}")
    truth = metrics["truth"]
    for index, name in enumerate(D.CLASSES):
        log(f"  {name:<8}{metrics['precision'][index]:>10.3f}{metrics['recall'][index]:>8.3f}"
            f"{int((truth == index).sum()):>9}")
    log(f"  confusion (rows = truth):\n{np.array2string(result['confusion'], max_line_width=120)}")


def threshold_table(probabilities, y):
    maxp = probabilities.max(1)
    predicted = probabilities.argmax(1)
    tap = y >= D.TAP0
    rows = []
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        accepted = (predicted >= D.TAP0) & (maxp >= threshold)
        rows.append(dict(threshold=threshold,
                         tap_hit=float((accepted[tap] & (predicted[tap] == y[tap])).mean()),
                         none_false_accept=float(accepted[~tap].mean()) if (~tap).any()
                         else float("nan")))
    return rows


# ----------------------------------------------------------------------------- CV
SCREEN = {
    "v11-mlp64": dict(h_mlp=64),
    "v11-mlp32": dict(h_mlp=32),
    "v11-mlp128": dict(h_mlp=128),
    "v11-gru-only": dict(use_mlp=False),
}


def build_config(args, **overrides):
    cfg = M.Config(epochs=args.epochs, steps=args.steps, batch=args.batch)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def cross_validate(cache, split, configs, device, folds, seeds, log_path=None):
    results = []
    for name, cfg in configs.items():
        log(f"\n--- {name}: mlp {cfg.h_mlp if cfg.use_mlp else 'off'} "
            f"({M.model_params(cfg) / 1e3:.0f}k params, {cfg.macs() / 1e6:.2f}M MACs) ---")
        runs = []
        for fold in folds:
            train = M.Data(cache, split["folds"][fold]["train"], device, verbose=fold == folds[0])
            val = M.Data(cache, split["folds"][fold]["val"], device)
            for seed in seeds:
                started = time.time()
                model, history, best = M.train_model(cfg, train, val, len(D.CLASSES), seed, device,
                                                     log, verbose=True)
                result = evaluate(model, val)
                runs.append(dict(fold=fold, seed=seed, best_epoch=best + 1,
                                 metrics={k: v for k, v in result["metrics"].items()
                                          if k not in ("prediction", "truth")},
                                 seconds=time.time() - started))
                log(f"    -> fold {fold} seed {seed}: best ep {best + 1} | "
                    f"bal-acc {result['metrics']['balanced_accuracy']:.4f} "
                    f"tap {result['metrics']['tap_accuracy']:.4f} "
                    f"none {result['metrics']['reject_accuracy']:.4f}")
        summary = dict(name=name, config=cfg,
                       bal=float(np.mean([r["metrics"]["balanced_accuracy"] for r in runs])),
                       bal_std=float(np.std([r["metrics"]["balanced_accuracy"] for r in runs])),
                       f1=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                       tap=float(np.mean([r["metrics"]["tap_accuracy"] for r in runs])),
                       none=float(np.mean([r["metrics"]["reject_accuracy"] for r in runs])),
                       epochs=[r["best_epoch"] for r in runs],
                       params=M.model_params(cfg), macs=cfg.macs(), runs=runs)
        results.append(summary)
        log(f"  CV {name:<14} bal-acc {summary['bal']:.4f} +-{summary['bal_std']:.4f} | "
            f"F1 {summary['f1']:.4f} | tap {summary['tap']:.4f} | none {summary['none']:.4f} | "
            f"{summary['params'] / 1e3:.0f}k params {summary['macs'] / 1e6:.2f}M MACs")
    log("\n  summary (sorted by balanced accuracy)")
    for summary in sorted(results, key=lambda s: -s["bal"]):
        log(f"    {summary['name']:<14} {summary['bal']:.4f}  tap {summary['tap']:.4f}  "
            f"none {summary['none']:.4f}  {summary['params'] / 1e3:.0f}k  "
            f"{summary['macs'] / 1e6:.2f}M")
    if log_path:
        dump([{k: v for k, v in s.items() if k != "runs"} for s in results], log_path)
    return results


def cross_source(cache, cfg, device):
    """Train on one data family, test on the other (old continuous recordings vs new dumps)."""
    arrays = cache["arrays"]
    ok = arrays["ok"]
    source = arrays["source"]
    kind = arrays["kind"]
    is_v9 = np.array([str(s).startswith("v9/") for s in source])
    taps = arrays["y"] >= D.TAP0
    out = {}
    for name, train_mask, test_mask in (
            ("v9 -> mark", is_v9 & ok & taps, (~is_v9) & ok & taps),
            ("mark -> v9", (~is_v9) & ok & taps, is_v9 & ok & taps)):
        train_ids = [int(i) for i in np.where(train_mask)[0]]
        test_ids = [int(i) for i in np.where(test_mask)[0]]
        train = M.Data(cache, train_ids, device)
        test = M.Data(cache, test_ids, device)
        model, _history, _best = M.train_model(cfg, train, None, len(D.CLASSES), 0, device, log,
                                               verbose=False)
        metrics = evaluate(model, test)["metrics"]
        out[name] = dict(balanced=metrics["balanced_accuracy"], accuracy=metrics["accuracy"],
                         tap=metrics["tap_accuracy"], n_train=len(train_ids), n_test=len(test_ids))
        log(f"  {name}: balanced {metrics['balanced_accuracy']:.4f} | tap "
            f"{metrics['tap_accuracy']:.4f} | n_train {len(train_ids)} n_test {len(test_ids)}")
    return out


def none_breakdown(model, cache, ids, device):
    """Recall on silence windows vs on the actual reject dumps."""
    data = M.Data(cache, ids, device)
    result = evaluate(model, data)
    prediction = result["metrics"]["prediction"]
    truth = result["metrics"]["truth"]
    kind = cache["arrays"]["kind"][ids]
    out = {}
    for label in ("silence", "reject"):
        mask = (kind == label) & (truth == 0)
        if mask.any():
            out[label] = float((prediction[mask] == 0).mean())
    return out


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="all",
                        choices=["prep", "screen", "confirm", "final", "all"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=69)
    parser.add_argument("--force-prep", action="store_true")
    parser.add_argument("--screen-folds", default="0,1")
    parser.add_argument("--screen-seeds", default="0")
    parser.add_argument("--confirm-folds", default="0,1,2,3,4")
    parser.add_argument("--confirm-seeds", default="0,1")
    parser.add_argument("--configs", default="")
    parser.add_argument("--top", type=int, default=2)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    global TEE, START
    START = time.time()
    for directory in (LOG_DIR, CKPT_DIR, EXPORT_DIR):
        directory.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"tapnet_v11_{args.stage}_{stamp}.log"
    TEE = Tee(log_path)
    sys.stdout = TEE
    sys.stderr = TEE

    if args.quick:
        args.epochs, args.steps = 8, 30
        args.screen_folds, args.screen_seeds = "0", "0"
        args.confirm_folds, args.confirm_seeds, args.top = "0", "0", 1
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high"); torch.backends.cudnn.benchmark = True
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    args.screen_folds = [int(v) for v in args.screen_folds.split(",") if v]
    args.screen_seeds = [int(v) for v in args.screen_seeds.split(",") if v]
    args.confirm_folds = [int(v) for v in args.confirm_folds.split(",") if v]
    args.confirm_seeds = [int(v) for v in args.confirm_seeds.split(",") if v]

    log("#" * 92)
    log(f"TapNet v11 (IMU only, taps + reject) | stage {args.stage} | "
        f"{datetime.now().isoformat(timespec='seconds')}")
    log(f"torch {torch.__version__} | device {args.device} | cuda {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    log("#" * 92)

    try:
        cache = D.prepare(CACHE, force=args.force_prep, verbose=True)
        split = D.make_split(cache, seed=args.seed)
        arrays = cache["arrays"]
        log(f"\nwindow: IMU {D.PRE_MS:g} ms before .. {D.POST_MS:g} ms after the impact, "
            f"{D.GRID_N} samples @ {D.FS} Hz (accel g + gyro rad/s)")
        log("split (grouped by recording, stratified by class x source):")
        log(D.split_summary(cache, split))

        if args.stage == "prep":
            log("\nprep done.")
            return

        names = [n.strip() for n in args.configs.split(",") if n.strip()] or list(SCREEN)
        configs = {name: build_config(args, **SCREEN[name]) for name in names}

        if args.stage in ("screen", "all"):
            log("\n" + "=" * 92)
            log(f"SCREEN: {len(configs)} configs x folds {args.screen_folds} "
                f"x seeds {args.screen_seeds}")
            log("=" * 92)
            screen = cross_validate(cache, split, configs, args.device, args.screen_folds,
                                    args.screen_seeds, str(LOG_DIR / f"v11_screen_{stamp}.json"))
            if args.stage == "screen":
                log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
                return
            best_names = [s["name"] for s in sorted(screen, key=lambda s: -s["bal"])][:args.top]
        else:
            best_names = names[:args.top]

        if args.stage in ("confirm", "all"):
            confirm = {name: configs[name] for name in best_names}
            log("\n" + "=" * 92)
            log(f"CONFIRM: {list(confirm)} x folds {args.confirm_folds} x seeds {args.confirm_seeds}")
            log("=" * 92)
            confirmed = cross_validate(cache, split, confirm, args.device, args.confirm_folds,
                                       args.confirm_seeds,
                                       str(LOG_DIR / f"v11_confirm_{stamp}.json"))
            confirmed.sort(key=lambda s: -s["bal"])
            dump([{k: v for k, v in s.items() if k != "runs"} for s in confirmed],
                 str(LOG_DIR / "v11_confirmed_latest.json"))

            log("\ncross-source diagnostic (train on one data family, test on the other, taps only):")
            cross = cross_source(cache, confirmed[0]["config"], args.device)
            dump(cross, str(LOG_DIR / f"v11_cross_{stamp}.json"))
            if args.stage == "confirm":
                log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
                return
        else:
            confirmed = [dict(name=best_names[0], config=configs[best_names[0]], epochs=[args.epochs])]

        # ---------------- final
        best = confirmed[0]
        cfg = best["config"]
        epochs = int(np.median([max(5, int(e)) for e in best.get("epochs", [args.epochs])]))
        cfg.epochs = epochs
        log("\n" + "=" * 92)
        log(f"FINAL: {best['name']} on {len(split['dev'])} dev windows for {epochs} epochs "
            f"(seed {args.seed}); {len(split['test'])} test windows stay unseen")
        log("=" * 92)
        train = M.Data(cache, split["dev"], args.device, verbose=True)
        model, history, _best = M.train_model(cfg, train, None, len(D.CLASSES), args.seed,
                                              args.device, log, verbose=True)
        torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, config=cfg,
                        classes=list(D.CLASSES), epochs=epochs, history=history),
                   CKPT_DIR / "final_v11.pt")

        test = M.Data(cache, split["test"], args.device)
        result = evaluate(model, test)
        report("TEST", result)
        breakdown = none_breakdown(model, cache, split["test"], args.device)
        log(f"  none breakdown: {breakdown}")
        plot = LOG_DIR / f"v11_confusion_{stamp}.png"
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
        axes[0].set_title("v11 test confusion")
        axes[1].bar(D.CLASSES, np.diag(normalised)); axes[1].set_ylim(0, 1)
        axes[1].set_title("per-class recall")
        plt.tight_layout(); plt.savefig(plot, dpi=120); plt.close()

        table = threshold_table(result["probabilities"], result["metrics"]["truth"])
        log("\n  operating table on test:")
        log(f"    {'thr':>5}{'tap_hit':>9}{'none_FA':>9}")
        for row in table:
            log(f"    {row['threshold']:>5.2f}{row['tap_hit']:>9.3f}"
                f"{row['none_false_accept']:>9.3f}")

        with torch.no_grad():
            reference = torch.softmax(M.predict(model, test), 1).cpu().numpy()
        parity_n = min(64, test.n)
        index = torch.arange(parity_n)
        R, _ = test.batch(index)
        info = X.save(model, str(EXPORT_DIR / "tapnet_v11.npz"), str(EXPORT_DIR / "tapnet_v11.json"),
                      D.CLASSES,
                      extra=dict(metrics=dict(test={k: v for k, v in result["metrics"].items()
                                                    if k not in ("prediction", "truth")},
                                              none_breakdown=breakdown,
                                              operating=table,
                                              cv=best.get("bal"), cv_name=best["name"]),
                                 training=dict(dev_windows=len(split["dev"]),
                                               test_windows=len(split["test"]),
                                               epochs=epochs, seed=args.seed)),
                      parity_windows=(R.cpu().numpy(), reference[:parity_n]))
        log(f"\n  exported {EXPORT_DIR / 'tapnet_v11.npz'} "
            f"({os.path.getsize(EXPORT_DIR / 'tapnet_v11.npz') / 1e3:.0f} kB), "
            f"torch<->numpy parity {info['parity']:.2e}")
        dump(dict(metrics=result["metrics"], breakdown=breakdown, operating=table,
                  cv=best.get("bal"), history=history),
             str(LOG_DIR / f"v11_final_{stamp}.json"))
        log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
    except Exception:
        log("\n" + "!" * 92)
        log(traceback.format_exc())
        log(f"FAILED after {seconds():.1f}s | log: {log_path}")
        raise
    finally:
        if TEE is not None:
            TEE.flush()


if __name__ == "__main__":
    main()
