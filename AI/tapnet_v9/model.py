"""TapHybrid: MLP branch + bidirectional GRU branch, fused for peak-gated tap classification.

The window is available in full when the model runs (the peak detector decides
*when*), so the GRU is bidirectional and pooled with attention; nothing is
streamed.  The MLP branch sees the same window average-pooled by `pool`, which
gives it a compact v8-style view of the onset while the GRU keeps the 400 Hz
temporal detail.
"""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import data as D

warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk of memory")


# ----------------------------------------------------------------------------- model
class TapHybrid(nn.Module):
    def __init__(self, n_cls: int, W: int, ch: int = 6, h_gru: int = 48, h_mlp: int = 128,
                 pool: int = 2, drop: float = 0.3, drop_head: float = 0.2, attn: int = 32,
                 bidir: bool = True, use_raw: bool = True, use_gru: bool = True,
                 use_mlp: bool = True, h_head: int = 128):
        super().__init__()
        if W % pool:
            raise ValueError("W must be divisible by pool")
        self.W, self.ch, self.pool = W, ch, pool
        self.use_raw, self.use_gru, self.use_mlp = use_raw, use_gru, use_mlp
        self.bidir = bidir
        self.C = ch * (2 if use_raw else 1)
        self.register_buffer("scale_d", torch.ones(ch))
        self.register_buffer("scale_r", torch.ones(ch))
        dg = dm = 0
        if use_gru:
            self.gru = nn.GRU(self.C, h_gru, batch_first=True, bidirectional=bidir)
            dg = h_gru * (2 if bidir else 1)
            self.attn = nn.Sequential(nn.Linear(dg, attn), nn.Tanh(), nn.Linear(attn, 1))
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear((W // pool) * self.C, h_mlp), nn.GELU(approximate="tanh"), nn.Dropout(drop),
                nn.Linear(h_mlp, h_mlp), nn.GELU(approximate="tanh"), nn.Dropout(drop),
            )
            dm = h_mlp
        self.head = nn.Sequential(
            nn.LayerNorm(dg + dm),
            nn.Linear(dg + dm, h_head), nn.GELU(approximate="tanh"), nn.Dropout(drop_head),
            nn.Linear(h_head, n_cls),
        )

    def prep(self, R: torch.Tensor) -> torch.Tensor:
        """R: (B, W+1, 6) raw (accel g, gyro rad/s) -> (B, W, C) normalised features."""
        d = R[:, 1:] - R[:, :-1]
        x = d / self.scale_d
        if self.use_raw:
            r = R[:, 1:] - R[:, 1:].mean(1, keepdim=True)
            x = torch.cat([x, r / self.scale_r], 2)
        return x

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        x = self.prep(R)
        feats = []
        if self.use_gru:
            h, _ = self.gru(x)                                   # (B, W, dg)
            a = F.softmax(self.attn(h), dim=1)                   # (B, W, 1)
            feats.append((h * a).sum(1))
        if self.use_mlp:
            xp = F.avg_pool1d(x.transpose(1, 2), self.pool).flatten(1)
            feats.append(self.mlp(xp))
        return self.head(torch.cat(feats, 1) if len(feats) > 1 else feats[0])


def model_macs(cfg: dict, W: int, n_cls: int) -> float:
    C = 6 * (2 if cfg.get("use_raw", True) else 1)
    m = 0.0
    if cfg.get("use_gru", True):
        H = cfg["h_gru"]
        dg = H * (2 if cfg.get("bidir", True) else 1)
        m += W * 3 * H * (C + H) * (2 if cfg.get("bidir", True) else 1)
        m += W * dg * cfg.get("attn", 32)
        m += dg * cfg.get("h_head", 128)
    if cfg.get("use_mlp", True):
        m += (W // cfg.get("pool", 2)) * C * cfg["h_mlp"] + cfg["h_mlp"] ** 2
        m += cfg["h_mlp"] * cfg.get("h_head", 128)
    m += 2 * cfg.get("h_head", 128) * n_cls
    return m


# ----------------------------------------------------------------------------- Muon (from v3/v8)
class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps, weight_decay=weight_decay))

    @staticmethod
    def _ns(G_, steps):
        a, b, c = 3.4445, -4.7750, 2.0315
        X = G_ / (G_.norm() + 1e-7)
        tr = X.size(0) > X.size(1)
        if tr:
            X = X.T
        for _ in range(steps):
            A = X @ X.T
            X = a * X + (b * A + c * A @ A) @ X
        return X.T if tr else X

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                st["buf"].lerp_(p.grad, 1 - g["momentum"])
                u = p.grad.lerp(st["buf"], g["momentum"])                      # nesterov
                u = self._ns(u, g["ns_steps"]) * max(1, p.size(0) / p.size(1)) ** 0.5
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"])


# ----------------------------------------------------------------------------- augmentation
def augment(R: torch.Tensor, sigma: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Physically plausible light augmentation of raw windows (B, W+1, 6)."""
    B = R.shape[0]
    dev = R.device
    mean = R.mean(1, keepdim=True)
    hp = R - mean
    lo, hi = cfg.get("gain", (0.5, 1.6))
    gain = torch.exp(torch.empty(B, 1, 1, device=dev).uniform_(math.log(lo), math.log(hi)))
    out = mean + hp * gain
    p_tilt = cfg.get("p_tilt", 0.5)
    if p_tilt > 0:
        mask = (torch.rand(B, 1, 1, device=dev) < p_tilt).float()
        ang = torch.randn(B, 3, device=dev) * math.radians(cfg.get("tilt_deg", 5.0))
        K = torch.zeros(B, 3, 3, device=dev)
        K[:, 0, 1], K[:, 0, 2] = -ang[:, 2], ang[:, 1]
        K[:, 1, 0], K[:, 1, 2] = ang[:, 2], -ang[:, 0]
        K[:, 2, 0], K[:, 2, 1] = -ang[:, 1], ang[:, 0]
        Rm = torch.matrix_exp(K)
        rot = torch.cat([torch.einsum("bij,btj->bti", Rm, out[..., :3]),
                         torch.einsum("bij,btj->bti", Rm, out[..., 3:])], 2)
        out = mask * rot + (1 - mask) * out
    if cfg.get("p_noise", 1.0) > 0:
        amp = torch.rand(B, 1, 1, device=dev) * cfg.get("noise_scale", 1.0)
        out = out + torch.randn_like(out) * sigma.view(1, 1, 6) * amp * cfg.get("p_noise", 1.0)
    return out


# ----------------------------------------------------------------------------- helpers
def lr_mult(s: int, total: int, warm: int = 100) -> float:
    if s < warm:
        return (s + 1) / warm
    return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, bs: int = 4096) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def class_metrics(logits: torch.Tensor, y: torch.Tensor, n_cls: int) -> dict:
    pred = logits.argmax(1).cpu().numpy()
    yy = y.cpu().numpy()
    rec = []
    for c in range(n_cls):
        m = yy == c
        rec.append(float((pred[m] == c).mean()) if m.any() else float("nan"))
    rec = np.array(rec)
    loss = F.cross_entropy(logits, y, reduction="none")
    bal = np.array([loss[y == c].mean().item() for c in range(n_cls) if bool((y == c).any())])
    return dict(macro_f1=float(f1_score(yy, pred, average="macro", zero_division=0)),
                acc=float((pred == yy).mean()),
                bal_acc=float(np.nanmean(rec)),
                bal_loss=float(np.mean(bal)) if len(bal) else float("nan"),
                recall=rec.tolist())


@torch.no_grad()
def make_scales(trainset: "D.TapWindows", rng: np.random.Generator, n: int = 4000, device="cpu"):
    x, _ = trainset.sample_batch(min(n, max(256, len(trainset) * 4)), rng)
    xt = torch.from_numpy(x).to(device)
    d = (xt[:, 1:] - xt[:, :-1]).reshape(-1, 6)
    r = (xt[:, 1:] - xt[:, 1:].mean(1, keepdim=True)).reshape(-1, 6)
    return d.std(0).clamp_min(1e-5), r.std(0).clamp_min(1e-5), d, xt


def sigma_from_diff(d: torch.Tensor) -> torch.Tensor:
    # robust per-sample sensor-noise estimate from the first difference
    return (1.4826 * d.abs().median(0).values / math.sqrt(2)).clamp_min(1e-6)


# ----------------------------------------------------------------------------- training
def build_model(cfg: dict, W: int, classes: list[str], device) -> TapHybrid:
    m = TapHybrid(len(classes), W, ch=6, h_gru=cfg.get("h_gru", 48), h_mlp=cfg.get("h_mlp", 128),
                  pool=cfg.get("pool", 2), drop=cfg.get("drop", 0.3), drop_head=cfg.get("drop_head", 0.2),
                  attn=cfg.get("attn", 32), bidir=cfg.get("bidir", True), use_raw=cfg.get("use_raw", True),
                  use_gru=cfg.get("use_gru", True), use_mlp=cfg.get("use_mlp", True),
                  h_head=cfg.get("h_head", 128))
    m = m.to(device)
    if cfg.get("use_gru", True):
        m.gru.flatten_parameters()
    return m


def train_model(cfg: dict, trainset: "D.TapWindows", val: Optional[dict], classes: list[str],
                seed: int, device, log=print, verbose: bool = True):
    """Train one model.  val = dict(x=..., y=...) for early stopping; None -> fixed epochs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    W = trainset.W
    model = build_model(cfg, W, classes, device)
    scale_d, scale_r, d, _ = make_scales(trainset, rng, 4000, device)
    model.scale_d.copy_(scale_d)
    model.scale_r.copy_(scale_r)
    sigma = sigma_from_diff(d)
    muon_p = []
    if cfg.get("use_gru", True):
        muon_p.append(model.gru.weight_hh_l0)
    if cfg.get("use_mlp", True):
        muon_p.append(model.mlp[0].weight)
    muon_p = [p for p in muon_p if p.ndim == 2]
    ids = {id(p) for p in muon_p}
    opts = [torch.optim.AdamW([p for p in model.parameters() if id(p) not in ids],
                              lr=cfg.get("lr_adam", 2e-3), weight_decay=cfg.get("wd", 0.05))]
    if muon_p:
        opts.append(Muon(muon_p, lr=cfg.get("lr_muon", 0.02), weight_decay=cfg.get("wd", 0.05)))
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.get("ema", 0.995)))
    epochs, steps = cfg.get("epochs", 60), cfg.get("steps", 100)
    batch = cfg.get("batch", 256)
    total = epochs * steps
    step = 0
    best_key, best_state, best_ep = (-1e9, -1e9), None, epochs - 1
    hist = dict(loss=[], val_loss=[], val_f1=[], val_bal=[], val_acc=[], val_recall=[], sec=[])
    if verbose:
        log(f"    model: {sum(p.numel() for p in model.parameters())/1e3:.0f}k params, "
            f"{model_macs(cfg, W, len(classes))/1e6:.2f}M MACs/window | W={W} | classes={classes}")
    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        tot = torch.zeros((), device=device)
        for _ in range(steps):
            m = lr_mult(step, total)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = g["base_lr"] * m
            xb, yb = trainset.sample_batch(batch, rng, cfg.get("none_share", 0.35))
            xb = torch.from_numpy(xb).to(device, non_blocking=True)
            yb = torch.from_numpy(yb).to(device)
            if cfg.get("aug", True):
                xb = augment(xb, sigma, cfg)
            if cfg.get("mixup_p", 0.0) > 0 and rng.random() < cfg["mixup_p"]:
                lam = float(rng.beta(cfg.get("mixup_alpha", 0.2), cfg.get("mixup_alpha", 0.2)))
                perm = torch.randperm(len(xb), device=device)
                xb = lam * xb + (1 - lam) * xb[perm]
                logits = model(xb)
                loss = (lam * F.cross_entropy(logits, yb, label_smoothing=cfg.get("ls", 0.05)) +
                        (1 - lam) * F.cross_entropy(logits, yb[perm], label_smoothing=cfg.get("ls", 0.05)))
            else:
                loss = F.cross_entropy(model(xb), yb, label_smoothing=cfg.get("ls", 0.05))
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            ema.update_parameters(model)
            tot += loss.detach()
            step += 1
        hist["loss"].append(float(tot.item() / steps))
        hist["sec"].append(time.time() - t_ep)
        if val is not None:
            lg = predict_logits(ema.module, val["x"])
            cm = class_metrics(lg, val["y"], len(classes))
            hist["val_loss"].append(cm["bal_loss"])
            hist["val_f1"].append(cm["macro_f1"])
            hist["val_bal"].append(cm["bal_acc"])
            hist["val_acc"].append(cm["acc"])
            hist["val_recall"].append(cm["recall"])
            key = (cm["bal_acc"], -cm["bal_loss"])
            if key > best_key:
                best_key, best_ep = key, ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
            if verbose and (ep % 5 == 4 or ep == epochs - 1):
                log(f"    ep {ep+1:3d} train {hist['loss'][-1]:.3f} | val bal-loss {cm['bal_loss']:.3f} "
                    f"macro-F1 {cm['macro_f1']:.3f} bal-acc {cm['bal_acc']:.3f} acc {cm['acc']:.3f} "
                    f"| {hist['sec'][-1]:.1f}s")
    out = ema.module
    if best_state is not None:
        out.load_state_dict(best_state)
    out.eval()
    return out, hist, best_ep


# ----------------------------------------------------------------------------- event level
@torch.no_grad()
def event_tables(model: nn.Module, cache: dict, rec_ids: list[int], W: int, classes: list[str],
                 floors: list[float], delay_ms: float = 60.0, device="cpu", bs: int = 4096) -> dict:
    """Per floor: probabilities for every trigger at one delay (what Unity would run)."""
    recs = cache["meta"]["recs"]
    out = {}
    for f in floors:
        ev = D.eval_windows(cache, rec_ids, W, [f], delay_ms, classes)
        if len(ev["y"]) == 0:
            continue
        x = torch.from_numpy(np.ascontiguousarray(ev["x"])).to(device)
        logits = predict_logits(model, x, bs)
        probs = F.softmax(logits, 1)
        maxp, pred = probs.max(1)
        out[float(f)] = dict(rec=ev["rec"], imp=ev["imp"], y6=ev["y6"], maxp=maxp.cpu().numpy(),
                             pred=pred.cpu().numpy(), y=ev["y"])
    return out


def event_score(tables: dict, recs: list, rec_ids: list[int], classes: list[str], floor: float,
                thr: float) -> dict:
    """End-to-end simulation of TapInference: hit rate and accepted false/wrong fires per minute."""
    t = tables[float(floor)]
    ids = set(int(i) for i in rec_ids)
    tap0 = 0 if "none" not in classes else classes.index("none") + 1
    mins = sum(recs[i].dur for i in ids) / 60.0
    by_rec: dict[int, list[int]] = {}
    for k, r in enumerate(t["rec"]):
        by_rec.setdefault(int(r), []).append(k)
    hits = 0
    n_tap = 0
    false = 0
    flags = []
    flag_recs = []
    for i in sorted(ids):
        r = recs[i]
        ks = by_rec.get(i, [])
        acc = [k for k in ks if t["pred"][k] >= tap0 and t["maxp"][k] >= thr]
        if r.is_tap:
            n_tap += 1
            on = [k for k in ks if abs(t["imp"][k] - r.tp) <= D.ON_TAP_S] if r.tp is not None else []
            hit = False
            if on:
                k = min(on, key=lambda q: abs(t["imp"][q] - r.tp))
                hit = (k in acc) and classes[int(t["pred"][k])] == r.cls
            flags.append(hit)
            flag_recs.append(i)
            hits += int(hit)
            false += len(acc) - int(hit)
        else:
            false += len(acc)
    return dict(hit=(hits / n_tap if n_tap else float("nan")), false_per_min=(false / max(mins, 1e-9)),
                n_tap=n_tap, n_false=false, mins=mins, flags=np.array(flags, bool),
                flag_recs=np.array(flag_recs, int))


def pick_operating_point(tables: dict, recs: list, rec_ids: list[int], classes: list[str],
                         floors: list[float], thrs: np.ndarray, max_fa: float = 3.0,
                         lam: float = 0.03) -> dict:
    best = dict(score=-1e18, floor=floors[0], thr=0.5, hit=0.0, fa=1e9)
    for f in floors:
        if float(f) not in tables:
            continue
        for t in thrs:
            s = event_score(tables, recs, rec_ids, classes, f, float(t))
            sc = s["hit"] - lam * s["false_per_min"] - (1e3 if s["false_per_min"] > max_fa else 0)
            if sc > best["score"] + 1e-9:
                best = dict(score=sc, floor=float(f), thr=float(t), hit=s["hit"], fa=s["false_per_min"])
    return best


def operating_table(tables: dict, recs: list, rec_ids: list[int], classes: list[str],
                    floors: list[float], thrs: np.ndarray) -> list[dict]:
    rows = []
    for f in floors:
        if float(f) not in tables:
            continue
        for t in thrs:
            s = event_score(tables, recs, rec_ids, classes, f, float(t))
            rows.append(dict(floor=float(f), thr=float(t), hit=s["hit"], fa=s["false_per_min"]))
    return rows


# ----------------------------------------------------------------------------- cross validation
def cross_validate(cache: dict, split: dict, cfg: dict, classes: list[str], device, log=print,
                   folds: Optional[list[int]] = None, seeds: Optional[list[int]] = None,
                   val_floors: Optional[list[float]] = None, verbose: bool = True) -> dict:
    """Grouped K-fold CV on the dev set; returns per-fold metrics (no models kept)."""
    recs = cache["meta"]["recs"]
    W = int(round(cfg["win_s"] * D.FS))
    val_floors = val_floors or cfg.get("val_floors", [200.0, 300.0])
    folds = folds if folds is not None else list(range(len(split["folds"])))
    seeds = seeds or [0]
    runs = []
    for fi in folds:
        tr_ids, va_ids = split["folds"][fi]["train"], split["folds"][fi]["val"]
        trainset = D.TapWindows(cache, tr_ids, W, classes, cfg.get("train_floors", D.TRAIN_FLOORS), seed=fi,
                                source_balance=cfg.get("source_balance", False))
        val = D.eval_windows(cache, va_ids, W, val_floors, 60.0, classes)
        val_t = dict(x=torch.from_numpy(np.ascontiguousarray(val["x"])).to(device),
                     y=torch.from_numpy(val["y"]).to(device))
        for seed in seeds:
            if verbose:
                log(f"  fold {fi} seed {seed}: train triggers {len(trainset)}  val windows {len(val['y'])} "
                    f"{dict((classes[c], int((val['y'] == c).sum())) for c in range(len(classes)))}")
            model, hist, best_ep = train_model(cfg, trainset, val_t, classes, seed, device, log, verbose)
            lg = predict_logits(model, val_t["x"])
            cm = class_metrics(lg, val_t["y"], len(classes))
            runs.append(dict(fold=fi, seed=seed, metrics=cm, best_epoch=best_ep + 1, hist=hist,
                             n_train=len(trainset), n_val=len(val["y"])))
            if verbose:
                log(f"    -> fold {fi} seed {seed}: best ep {best_ep+1} | val macro-F1 {cm['macro_f1']:.3f} "
                    f"bal-acc {cm['bal_acc']:.3f} | recall {[round(x,2) for x in cm['recall']]}")
    return dict(runs=runs, cfg=cfg, classes=classes, W=W)


def summarize_cv(cv: dict, classes: list[str]) -> dict:
    runs = cv["runs"]
    m = lambda key: float(np.mean([r["metrics"][key] for r in runs]))
    s = lambda key: float(np.std([r["metrics"][key] for r in runs]))
    rec = np.array([r["metrics"]["recall"] for r in runs])
    return dict(name=cv["cfg"].get("name", "?"), f1=m("macro_f1"), f1_std=s("macro_f1"),
                bal=m("bal_acc"), bal_std=s("bal_acc"), acc=m("acc"),
                recall=np.nanmean(rec, 0).round(3).tolist(),
                epochs=[r["best_epoch"] for r in runs],
                params=cv["cfg"].get("params", 0), macs=cv["cfg"].get("macs", 0), cfg=cv["cfg"])
