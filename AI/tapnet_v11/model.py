"""TapNet v11 — v9's hybrid (BiGRU + attention ‖ MLP) made IMU-only, smaller and faster.

    raw window (41, 6)                       accel g, gyro rad/s, 400 Hz
      d = R[1:] - R[:-1]                     r = R[1:] - mean(R[1:])
      x = concat(d / scale_d, r / scale_r)   (B, 40, 12)
    ├─ BiGRU(48) → attention pooling → 96
    └─ avg_pool(x, 2) → flatten (240) → Linear(240 → 64) → GELU → Dropout      ← one layer now
    concat(96, 64) = 160 → LayerNorm → Linear(160 → 128) → GELU → Dropout → Linear(128 → 6)

v9 was 160 k parameters / 2.58 M MACs; this is ≈ 55 k / ≈ 0.73 M — the MLP branch went from
128+128 hidden units to one layer of 64, which is where most of the saving is.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score


@dataclass
class Config:
    name: str = "v11"
    h_gru: int = 48
    h_mlp: int = 64            # one hidden layer (v9: 128 + 128)
    h_head: int = 128
    attn: int = 16
    pool: int = 2
    use_mlp: bool = True
    drop: float = 0.3
    drop_head: float = 0.2
    epochs: int = 50
    steps: int = 80
    batch: int = 256
    none_share: float = 0.35
    lr_adam: float = 2e-3
    lr_muon: float = 0.02
    wd: float = 0.05
    ls: float = 0.05
    ema: float = 0.995
    gain: tuple = (0.5, 1.6)
    tilt_deg: float = 5.0
    p_tilt: float = 0.5
    noise_scale: float = 1.0

    def macs(self, n_cls=6, w=40):
        c = 12
        gru = w * 3 * self.h_gru * (c + self.h_gru) * 2
        attn = w * 2 * self.h_gru * self.attn
        mlp = (w // self.pool) * c * self.h_mlp if self.use_mlp else 0
        head = (2 * self.h_gru + (self.h_mlp if self.use_mlp else 0)) * self.h_head + \
            self.h_head * n_cls
        return gru + attn + mlp + head


# ----------------------------------------------------------------------------- model
class TapNetV11(nn.Module):
    def __init__(self, n_cls: int = 6, w: int = 40, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg or Config()
        self.W, self.n_cls = w, n_cls
        self.C = 12
        self.register_buffer("scale_d", torch.ones(6))
        self.register_buffer("scale_r", torch.ones(6))
        self.gru = nn.GRU(self.C, self.cfg.h_gru, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(2 * self.cfg.h_gru, self.cfg.attn), nn.Tanh(),
                                  nn.Linear(self.cfg.attn, 1))
        if self.cfg.use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear((w // self.cfg.pool) * self.C, self.cfg.h_mlp),
                nn.GELU(approximate="tanh"), nn.Dropout(self.cfg.drop))
        width = 2 * self.cfg.h_gru + (self.cfg.h_mlp if self.cfg.use_mlp else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, self.cfg.h_head), nn.GELU(approximate="tanh"),
            nn.Dropout(self.cfg.drop_head),
            nn.Linear(self.cfg.h_head, n_cls))

    def prep(self, R):
        d = R[:, 1:] - R[:, :-1]
        r = R[:, 1:] - R[:, 1:].mean(1, keepdim=True)
        return torch.cat([d / self.scale_d, r / self.scale_r], 2)

    def forward(self, R):
        x = self.prep(R)
        hidden, _ = self.gru(x)
        weight = F.softmax(self.attn(hidden), dim=1)
        pooled = (hidden * weight).sum(1)
        if not self.cfg.use_mlp:
            return self.head(pooled)
        flat = F.avg_pool1d(x.transpose(1, 2), self.cfg.pool).flatten(1)
        return self.head(torch.cat([pooled, self.mlp(flat)], 1))


def model_params(cfg: Config, n_cls: int = 6, w: int = 40) -> int:
    return sum(p.numel() for p in TapNetV11(n_cls=n_cls, w=w, cfg=cfg).parameters())


# ----------------------------------------------------------------------------- Muon + augmentation
class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps,
                                      weight_decay=weight_decay))

    @staticmethod
    def _ns(matrix, steps):
        a, b, c = 3.4445, -4.7750, 2.0315
        x = matrix / (matrix.norm() + 1e-7)
        transposed = x.size(0) > x.size(1)
        if transposed:
            x = x.T
        for _ in range(steps):
            gram = x @ x.T
            x = a * x + (b * gram + c * gram @ gram) @ x
        return x.T if transposed else x

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(parameter)
                state["buf"].lerp_(parameter.grad, 1 - group["momentum"])
                update = parameter.grad.lerp(state["buf"], group["momentum"])
                update = self._ns(update, group["ns_steps"]) * \
                    max(1, parameter.size(0) / parameter.size(1)) ** 0.5
                if group["weight_decay"]:
                    parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(update, alpha=-group["lr"])


def augment(R: torch.Tensor, sigma: torch.Tensor, cfg: Config, p: float = 0.7) -> torch.Tensor:
    """Gain on the motion part, small tilt, sensor noise (same recipe as v9)."""
    batch = R.shape[0]
    device = R.device
    mean = R.mean(1, keepdim=True)
    motion = R - mean
    gain = torch.exp(torch.empty(batch, 1, 1, device=device).uniform_(
        math.log(cfg.gain[0]), math.log(cfg.gain[1])))
    out = mean + motion * gain
    if cfg.p_tilt > 0:
        mask = (torch.rand(batch, 1, 1, device=device) < cfg.p_tilt).float()
        angle = torch.randn(batch, 3, device=device) * math.radians(cfg.tilt_deg)
        skew = torch.zeros(batch, 3, 3, device=device)
        skew[:, 0, 1], skew[:, 0, 2] = -angle[:, 2], angle[:, 1]
        skew[:, 1, 0], skew[:, 1, 2] = angle[:, 2], -angle[:, 0]
        skew[:, 2, 0], skew[:, 2, 1] = -angle[:, 1], angle[:, 0]
        rotation = torch.matrix_exp(skew)
        rotated = torch.cat([torch.einsum("bij,btj->bti", rotation, out[..., :3]),
                             torch.einsum("bij,btj->bti", rotation, out[..., 3:])], 2)
        out = mask * rotated + (1 - mask) * out
    out = out + torch.randn_like(out) * sigma.view(1, 1, 6) * cfg.noise_scale
    keep = (torch.rand(batch, 1, 1, device=device) < p).float()
    return keep * out + (1 - keep) * R


# ----------------------------------------------------------------------------- training
def lr_mult(step, total, warm=100):
    if step < warm:
        return (step + 1) / warm
    return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


class Data:
    """Cached raw windows + class-balanced sampling."""

    def __init__(self, cache, indices, device, verbose=False):
        arrays = cache["arrays"]
        self.R = torch.from_numpy(arrays["imu"][indices]).to(device)
        self.y = torch.from_numpy(arrays["y"][indices]).to(device)
        self.kind = list(np.asarray(arrays["kind"])[np.asarray(indices)])
        self.n = len(indices)
        self.device = device
        diff = (self.R[:, 1:] - self.R[:, :-1]).reshape(-1, 6)
        self.sigma = (1.4826 * diff.abs().median(0).values / math.sqrt(2)).clamp_min(1e-6)
        if verbose:
            print(f"    data: {self.n} windows, sigma {self.sigma.cpu().numpy().round(4)}")

    def batch(self, index):
        return self.R[index], self.y[index]


class Sampler:
    """Class-balanced sampling, and inside `none` the silence windows and the reject dumps are
    balanced 50/50 — otherwise the 3 300 silence windows would drown the 147 reject dumps."""

    def __init__(self, y, n_cls, generator, none_share=0.35, kind=None, silence_share_of_none=0.5):
        counts = torch.bincount(y, minlength=n_cls).float()
        share = torch.full((n_cls,), (1 - none_share) / max(1, n_cls - 1), device=y.device)
        share[0] = none_share
        share[counts == 0] = 0
        weight = (share / counts.clamp_min(1))[y]
        if kind is not None:
            none = y == 0
            reject = none & (kind == "reject")
            silence = none & (kind != "reject")
            if reject.any() and silence.any():
                weight = weight.clone()
                weight[silence] = share[0] * silence_share_of_none / silence.sum()
                weight[reject] = share[0] * (1 - silence_share_of_none) / reject.sum()
        self.weight = weight
        self.generator = generator

    def batch(self, n):
        return torch.multinomial(self.weight, n, replacement=True, generator=self.generator)


def class_metrics(logits, y, n_cls):
    prediction = logits.argmax(1).cpu().numpy()
    truth = y.cpu().numpy()
    recall, precision = [], []
    for cls in range(n_cls):
        mask = truth == cls
        predicted = prediction == cls
        recall.append(float((prediction[mask] == cls).mean()) if mask.any() else float("nan"))
        precision.append(float((truth[predicted] == cls).mean()) if predicted.any() else float("nan"))
    tap = truth >= 1
    return dict(accuracy=float((prediction == truth).mean()),
                macro_f1=float(f1_score(truth, prediction, average="macro", zero_division=0)),
                balanced_accuracy=float(np.nanmean(recall)),
                tap_accuracy=float((prediction[tap] == truth[tap]).mean()) if tap.any() else float("nan"),
                reject_accuracy=float((prediction[~tap] == 0).mean()) if (~tap).any() else float("nan"),
                recall=recall, precision=precision, prediction=prediction, truth=truth)


@torch.no_grad()
def predict(model, data: Data, batch_size=2048):
    model.eval()
    outputs = []
    for start in range(0, data.n, batch_size):
        index = torch.arange(start, min(start + batch_size, data.n), device=data.device)
        R, _ = data.batch(index)
        outputs.append(model(R))
    return torch.cat(outputs)


def train_model(cfg: Config, train: Data, val: Data | None, n_cls: int, seed: int, device,
                log=print, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TapNetV11(n_cls=n_cls, w=train.R.shape[1] - 1, cfg=cfg).to(device)
    with torch.no_grad():
        x = model.prep(train.R)
        model.scale_d.copy_(x[..., :6].reshape(-1, 6).std(0).clamp_min(1e-5))
        model.scale_r.copy_(x[..., 6:].reshape(-1, 6).std(0).clamp_min(1e-5))
    generator = torch.Generator(device=train.device).manual_seed(seed)
    sampler = Sampler(train.y, n_cls, generator, cfg.none_share, kind=train.kind)
    muon = [model.gru.weight_hh_l0] + ([model.mlp[0].weight] if cfg.use_mlp else [])
    ids = {id(p) for p in muon}
    optimisers = [torch.optim.AdamW([p for p in model.parameters() if id(p) not in ids],
                                    lr=cfg.lr_adam, weight_decay=cfg.wd),
                  Muon(muon, lr=cfg.lr_muon, weight_decay=cfg.wd)]
    for optimiser in optimisers:
        for group in optimiser.param_groups:
            group["base_lr"] = group["lr"]
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.ema))
    history = dict(loss=[], val_bal=[], val_f1=[], val_tap=[], val_none=[], seconds=[])
    best_key, best_state, best_epoch = (-1.0, -1e9), None, cfg.epochs - 1
    total, step = cfg.epochs * cfg.steps, 0
    if verbose:
        print(f"    model: {model_params(cfg, n_cls, train.R.shape[1] - 1) / 1e3:.0f}k params, "
              f"{cfg.macs(n_cls, train.R.shape[1] - 1) / 1e6:.2f}M MACs/event")
    for epoch in range(cfg.epochs):
        started = time.time()
        model.train()
        running = torch.zeros((), device=device)
        for _ in range(cfg.steps):
            multiplier = lr_mult(step, total)
            for optimiser in optimisers:
                for group in optimiser.param_groups:
                    group["lr"] = group["base_lr"] * multiplier
            index = sampler.batch(cfg.batch)
            R, y = train.batch(index)
            R = augment(R, train.sigma, cfg)
            loss = F.cross_entropy(model(R), y, label_smoothing=cfg.ls)
            for optimiser in optimisers:
                optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for optimiser in optimisers:
                optimiser.step()
            ema.update_parameters(model)
            running += loss.detach()
            step += 1
        history["loss"].append(float(running.item() / cfg.steps))
        history["seconds"].append(time.time() - started)
        if val is not None:
            logits = predict(ema.module, val)
            metrics = class_metrics(logits, val.y, n_cls)
            history["val_bal"].append(metrics["balanced_accuracy"])
            history["val_f1"].append(metrics["macro_f1"])
            history["val_tap"].append(metrics["tap_accuracy"])
            history["val_none"].append(metrics["reject_accuracy"])
            key = (metrics["balanced_accuracy"], -0.0)
            if key > best_key:
                best_key, best_epoch = key, epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in ema.module.state_dict().items()}
            if verbose and (epoch % 5 == 4 or epoch == cfg.epochs - 1):
                log(f"    ep {epoch + 1:3d} train {history['loss'][-1]:.3f} | "
                    f"val bal-acc {metrics['balanced_accuracy']:.3f} F1 {metrics['macro_f1']:.3f} "
                    f"tap {metrics['tap_accuracy']:.3f} none {metrics['reject_accuracy']:.3f} | "
                    f"{history['seconds'][-1]:.1f}s")
    output = ema.module
    if best_state is not None:
        output.load_state_dict(best_state)
    output.eval()
    return output, history, best_epoch
