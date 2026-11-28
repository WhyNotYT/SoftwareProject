#!/usr/bin/env python3
"""TapNet v13 — design sweep (stacked GRU, multi-pooling, input LN), then final + export.

Stages: prep / screen / confirm / final / all

    cd AI
    .venv/bin/python train_tapnet_v13.py --stage all --device cuda
"""

from __future__ import annotations

import argparse
import itertools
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
from tapnet_v13 import model as M           # noqa: E402
from tapnet_v13 import export as X          # noqa: E402

CACHE = str(ROOT / "cache_v13" / "windows.npz")
LOG_DIR = ROOT / "logs"
CKPT_DIR = ROOT / "checkpoints_v13"
EXPORT_DIR = ROOT / "export_v13"

# design grid: encoder depth x pooling x MLP width/depth, within the ~10 M MAC phone budget
GRID = dict(h_gru=[96, 128], n_layers=[1, 2], pool=["multi", "attn"],
            h_mlp=[48, 64], n_mlp=[1, 2])
QUICK_GRID = dict(h_gru=[96], n_layers=[1, 2], pool=["multi"], h_mlp=[64], n_mlp=[1])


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
    TEE.write(message + "\n") if TEE is not None else print(message)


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


def evaluate(model, data, n_cls=6):
    with torch.no_grad():
        logits = M.predict(model, data)
    metrics = M.class_metrics(logits, data.y, n_cls)
    probabilities = torch.softmax(logits, 1).cpu().numpy()
    return dict(metrics=metrics, probabilities=probabilities,
                confusion=confusion_matrix(metrics["truth"], metrics["prediction"],
                                           labels=range(n_cls)))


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


def build_config(args, **overrides):
    cfg = M.Config(epochs=args.epochs, steps=args.steps, batch=args.batch,
                   silence_share_of_none=args.silence_share)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def grid_configs(args):
    grid = QUICK_GRID if args.grid == "quick" else GRID
    configs = []
    for h_gru, n_layers, pool, h_mlp, n_mlp in itertools.product(
            grid["h_gru"], grid["n_layers"], grid["pool"], grid["h_mlp"], grid["n_mlp"]):
        cfg = build_config(args, h_gru=h_gru, n_layers=n_layers, pool=pool,
                           h_mlp=h_mlp, n_mlp=n_mlp)
        macs = cfg.macs()
        if macs > args.max_macs * 1e6:
            continue
        configs.append((cfg.label(), cfg))
    if args.max_configs:
        configs = configs[:args.max_configs]
    return configs


def sweep(cache, split, configs, device, folds, seeds, log_path=None):
    results = []
    for name, cfg in configs:
        runs = []
        for fold in folds:
            train = M.Data(cache, split["folds"][fold]["train"], device)
            val = M.Data(cache, split["folds"][fold]["val"], device)
            for seed in seeds:
                started = time.time()
                model, history, best = M.train_model(cfg, train, val, len(D.CLASSES), seed,
                                                     device, log, verbose=False)
                result = evaluate(model, val)
                runs.append(dict(fold=fold, seed=seed, best_epoch=best + 1,
                                 metrics={k: v for k, v in result["metrics"].items()
                                          if k not in ("prediction", "truth")},
                                 seconds=time.time() - started))
        summary = dict(name=name, config=cfg,
                       bal=float(np.mean([r["metrics"]["balanced_accuracy"] for r in runs])),
                       bal_std=float(np.std([r["metrics"]["balanced_accuracy"] for r in runs])),
                       f1=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                       tap=float(np.mean([r["metrics"]["tap_accuracy"] for r in runs])),
                       none=float(np.mean([r["metrics"]["reject_accuracy"] for r in runs])),
                       epochs=[r["best_epoch"] for r in runs],
                       params=M.model_params(cfg), macs=cfg.macs(), runs=runs)
        results.append(summary)
        log(f"  {name:<26} bal {summary['bal']:.4f} +-{summary['bal_std']:.4f} | "
            f"F1 {summary['f1']:.4f} | tap {summary['tap']:.4f} | none {summary['none']:.4f} | "
            f"{summary['params'] / 1e3:5.0f}k params {summary['macs'] / 1e6:5.2f}M MACs | "
            f"ep {int(np.median(summary['epochs']))}")
        if log_path:
            dump([{k: v for k, v in s.items() if k != "runs"} for s in results], log_path)
    return results


def report(tag, result):
    metrics = result["metrics"]
    log(f"\n{tag}: {metrics['accuracy']:.4f} accuracy | {metrics['balanced_accuracy']:.4f} "
        f"balanced | {metrics['macro_f1']:.4f} macro-F1 | tap {metrics['tap_accuracy']:.4f} | "
        f"none {metrics['reject_accuracy']:.4f}")
    log(f"  {'class':<8}{'precision':>10}{'recall':>8}{'support':>9}")
    truth = metrics["truth"]
    for index, name in enumerate(D.CLASSES):
        log(f"  {name:<8}{metrics['precision'][index]:>10.3f}{metrics['recall'][index]:>8.3f}"
            f"{int((truth == index).sum()):>9}")
    log(f"  confusion (rows = truth):\n{np.array2string(result['confusion'], max_line_width=120)}")


def none_breakdown(model, cache, ids, device):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="all", choices=["prep", "screen", "confirm", "final", "all"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=69)
    parser.add_argument("--force-prep", action="store_true")
    parser.add_argument("--grid", default="full", choices=["full", "quick"])
    parser.add_argument("--max-configs", type=int, default=0)
    parser.add_argument("--max-macs", type=float, default=10.0, help="skip configs above N M MACs")
    parser.add_argument("--screen-folds", default="0,1")
    parser.add_argument("--screen-seeds", default="0")
    parser.add_argument("--confirm-folds", default="0,1,2,3,4")
    parser.add_argument("--confirm-seeds", default="0,1")
    parser.add_argument("--confirm-epochs", type=int, default=40)
    parser.add_argument("--top", type=int, default=4)
    parser.add_argument("--silence-share", type=float, default=0.5)
    parser.add_argument("--force-config", default="",
                        help="label of a grid config to train directly (skips screen/confirm)")
    parser.add_argument("--epochs-final", type=int, default=0, help="override the final epoch count")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--unity", action="store_true")
    args = parser.parse_args()

    global TEE, START
    START = time.time()
    for directory in (LOG_DIR, CKPT_DIR, EXPORT_DIR):
        directory.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"tapnet_v13_{args.stage}_{stamp}.log"
    TEE = Tee(log_path)
    sys.stdout = TEE
    sys.stderr = TEE

    if args.quick:
        args.epochs, args.steps = 10, 30
        args.screen_folds, args.screen_seeds = "0", "0"
        args.confirm_folds, args.confirm_seeds, args.top = "0", "0", 1
        args.grid, args.confirm_epochs = "quick", 10
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high"); torch.backends.cudnn.benchmark = True
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    for name in ("screen_folds", "screen_seeds", "confirm_folds", "confirm_seeds"):
        setattr(args, name, [int(v) for v in getattr(args, name).split(",") if v])

    log("#" * 96)
    log(f"TapNet v13 | stage {args.stage} | {datetime.now().isoformat(timespec='seconds')}")
    log(f"torch {torch.__version__} | device {args.device} | cuda {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    log("#" * 96)

    try:
        cache = D.prepare(CACHE, force=args.force_prep, verbose=True, none_target=None)
        split = D.make_split(cache, seed=args.seed)
        log("\nsplit:")
        log(D.split_summary(cache, split))
        log(f"\nwindow: IMU {D.PRE_MS:g} ms .. +{D.POST_MS:g} ms, {D.GRID_N} samples @ {D.FS} Hz")

        if args.stage == "prep":
            log("\nprep done.")
            return

        if args.stage in ("screen", "all"):
            configs = grid_configs(args)
            log("\n" + "=" * 96)
            log(f"SCREEN: {len(configs)} design configs x folds {args.screen_folds} "
                f"x seeds {args.screen_seeds} ({args.epochs} ep x {args.steps} steps, "
                f"<= {args.max_macs} M MACs)")
            log("=" * 96)
            results = sweep(cache, split, configs, args.device, args.screen_folds,
                            args.screen_seeds, str(LOG_DIR / f"v13_screen_{stamp}.json"))
            log("\n  screen ranking (by balanced accuracy)")
            for summary in sorted(results, key=lambda s: -s["bal"])[:15]:
                log(f"    {summary['name']:<26} {summary['bal']:.4f}  tap {summary['tap']:.4f}  "
                    f"none {summary['none']:.4f}  {summary['params'] / 1e3:5.0f}k  "
                    f"{summary['macs'] / 1e6:5.2f}M")
            if args.stage == "screen":
                log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
                return
            args.top_names = [s["name"] for s in sorted(results, key=lambda s: -s["bal"])][:args.top]
        else:
            args.top_names = None

        if args.force_config:
            args.top_names = [args.force_config]
        if args.stage in ("confirm", "all", "final"):
            if args.top_names is None:
                latest = LOG_DIR / "v13_confirmed_latest.json"
                if latest.is_file():
                    with open(latest) as handle:
                        args.top_names = [r["name"] for r in json.load(handle)][:args.top]
                else:
                    args.top_names = [name for name, _ in grid_configs(args)[:args.top]]
            all_configs = dict(grid_configs(args))
            confirm = {name: all_configs[name] for name in args.top_names if name in all_configs}
            if args.stage in ("confirm", "all"):
                for cfg in confirm.values():
                    cfg.epochs, cfg.steps = args.confirm_epochs, 80
                log("\n" + "=" * 96)
                log(f"CONFIRM: {list(confirm)} x folds {args.confirm_folds} "
                    f"x seeds {args.confirm_seeds} ({args.confirm_epochs} ep x 80 steps)")
                log("=" * 96)
                confirmed = sweep(cache, split, list(confirm.items()), args.device,
                                  args.confirm_folds, args.confirm_seeds,
                                  str(LOG_DIR / f"v13_confirm_{stamp}.json"))
                confirmed.sort(key=lambda s: -s["bal"])
                dump([{k: v for k, v in s.items() if k != "runs"} for s in confirmed],
                     str(LOG_DIR / "v13_confirmed_latest.json"))
                log("\n  confirm ranking")
                for summary in confirmed:
                    log(f"    {summary['name']:<26} {summary['bal']:.4f} +-{summary['bal_std']:.4f}"
                        f"  tap {summary['tap']:.4f}  none {summary['none']:.4f}  "
                        f"{summary['params'] / 1e3:5.0f}k  {summary['macs'] / 1e6:5.2f}M  "
                        f"ep {int(np.median(summary['epochs']))}")
                if args.stage == "confirm":
                    log(f"\nDONE in {seconds():.1f}s | log: {log_path}")
                    return
                best = confirmed[0]
                best_cfg = confirm[best["name"]]
                best_cfg.epochs = int(np.median([max(5, e) for e in best["epochs"]]))
            else:
                best_cfg = confirm[args.top_names[0]]
                best_cfg.epochs = args.epochs_final or args.epochs
                best = dict(name=args.top_names[0], config=best_cfg, bal=float("nan"))

        # ---------------- final
        log("\n" + "=" * 96)
        log(f"FINAL: {best['name']} on {len(split['dev'])} dev windows for {best_cfg.epochs} "
            f"epochs (seed {args.seed}); {len(split['test'])} test windows stay unseen")
        log("=" * 96)
        train = M.Data(cache, split["dev"], args.device, verbose=True)
        model, history, _ = M.train_model(best_cfg, train, None, len(D.CLASSES), args.seed,
                                          args.device, log, verbose=True)
        torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()},
                        config=best_cfg, classes=list(D.CLASSES), epochs=best_cfg.epochs,
                        history=history), CKPT_DIR / "final_v13.pt")

        test = M.Data(cache, split["test"], args.device)
        result = evaluate(model, test)
        report("TEST", result)
        breakdown = none_breakdown(model, cache, split["test"], args.device)
        log(f"  none breakdown: {breakdown}")
        table = threshold_table(result["probabilities"], result["metrics"]["truth"])
        log("\n  operating table on test:")
        log(f"    {'thr':>5}{'tap_hit':>9}{'none_FA':>9}")
        for row in table:
            log(f"    {row['threshold']:>5.2f}{row['tap_hit']:>9.3f}"
                f"{row['none_false_accept']:>9.3f}")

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
        axes[0].set_title("v13 test confusion")
        axes[1].bar(D.CLASSES, np.diag(normalised)); axes[1].set_ylim(0, 1)
        axes[1].set_title("per-class recall")
        plt.tight_layout(); plt.savefig(LOG_DIR / f"v13_confusion_{stamp}.png", dpi=120)
        plt.close()

        with torch.no_grad():
            reference = torch.softmax(M.predict(model, test), 1).cpu().numpy()
        count = min(64, test.n)
        R, _ = test.batch(torch.arange(count))
        info = X.save(model, str(EXPORT_DIR / "tapnet_v13.npz"),
                      str(EXPORT_DIR / "tapnet_v13.json"), D.CLASSES,
                      extra=dict(metrics=dict(test={k: v for k, v in result["metrics"].items()
                                                    if k not in ("prediction", "truth")},
                                              none_breakdown=breakdown, operating=table,
                                              cv=best.get("bal"), name=best["name"]),
                                 training=dict(dev_windows=len(split["dev"]),
                                               test_windows=len(split["test"]),
                                               epochs=best_cfg.epochs, seed=args.seed)),
                      parity_windows=(R.cpu().numpy(), reference[:count]))
        log(f"\n  exported {EXPORT_DIR / 'tapnet_v13.npz'} "
            f"({os.path.getsize(EXPORT_DIR / 'tapnet_v13.npz') / 1e3:.0f} kB), "
            f"torch<->numpy parity {info['parity']:.2e}")

        if args.unity:
            arrays, meta = X.load(str(EXPORT_DIR / "tapnet_v13.npz"),
                                  str(EXPORT_DIR / "tapnet_v13.json"))
            info_bytes = X.export_bytes(arrays, meta, str(EXPORT_DIR / "tapnet_v13.bytes"))
            with open(EXPORT_DIR / "parity_vector_v13.json", "w", encoding="utf-8") as handle:
                json.dump(dict(input=R[0].cpu().tolist(), logits=reference[0].tolist(),
                               inputs=R.cpu().tolist(), logits_all=reference[:count].tolist(),
                               classes=D.CLASSES, fs=D.FS, window=D.GRID_N - 1,
                               samples_needed=D.GRID_N), handle)
            log(f"  exported {EXPORT_DIR / 'tapnet_v13.bytes'} "
                f"({info_bytes['size'] / 1024:.1f} kB, {len(info_bytes['arrays'])} arrays)")

        dump(dict(metrics=result["metrics"], breakdown=breakdown, operating=table,
                  cv=best.get("bal"), name=best["name"], config=asdict(best_cfg),
                  history=history), str(LOG_DIR / f"v13_final_{stamp}.json"))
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
