"""TapNet v13 — v12's IMU window and recipe with an upgraded GRU -> pooling -> MLP trunk.

Changes vs v12 (all switchable, swept in train_tapnet_v13.py):

    input        LayerNorm over the 12 feature channels per timestep (before the GRU)
    encoder      *stacked* BiGRU, `n_layers` layers, residual between layers
    pooling      "attn"  : learned attention pooling over time            (v12)
                 "multi" : concat[attention, mean, max] over time         (3 x wider summary)
    MLP          n_mlp layers after the pooled vector, first maps 2H*pool_factor -> h_mlp
    head         LayerNorm -> Linear(h_mlp -> h_head) -> GELU -> Dropout -> Linear(h_head -> 6)

Phone budget: the current g96 model runs in ~20 ms/window, so we can afford ~4x the MACs
(the 3x-size v12 was ~9.7 M MACs and still ran fine).  The sweep stays within ~10 M MACs.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score


@dataclass
class Config:
    h_gru: int = 96
    n_layers: int = 1
    pool: str = "multi"            # "attn" | "multi"
    h_mlp: int = 64
    n_mlp: int = 1
    h_head: int = 128
    attn: int = 16
    in_ln: bool = True
    drop: float = 0.3
    drop_head: float = 0.2
    epochs: int = 26
    steps: int = 80
    batch: int = 256
    none_share: float = 0.35
    silence_share_of_none: float | None = 0.5
    lr_adam: float = 2e-3
    lr_muon: float = 0.02
    wd: float = 0.05
    ls: float = 0.05
    ema: float = 0.995
    gain: tuple = (0.5, 1.6)
    tilt_deg: float = 5.0
    p_tilt: float = 0.5
    noise_scale: float = 1.0

    @property
    def pool_factor(self) -> int:
        return 3 if self.pool == "multi" else 1

    def macs(self, n_cls=6, w=40, c=12):
        gru = sum(w * 3 * self.h_gru * (c + self.h_gru) * 2 if i == 0 else
                  w * 3 * self.h_gru * (2 * self.h_gru + self.h_gru) * 2
                  for i in range(self.n_layers))
        attn = w * 2 * self.h_gru * self.attn
        pooled = 2 * self.h_gru * self.pool_factor
        mlp = pooled * self.h_mlp + (self.n_mlp - 1) * self.h_mlp * self.h_mlp
        head = self.h_mlp * self.h_head + self.h_head * n_cls
        return gru + attn + mlp + head

    def label(self):
        return (f"g{self.h_gru}x{self.n_layers}-{self.pool[:3]}-m{self.h_mlp}x{self.n_mlp}"
                f"-h{self.h_head}")


class TapNetV13(nn.Module):
    def __init__(self, n_cls: int = 6, w: int = 40, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg or Config()
        self.W, self.n_cls = w, n_cls
        self.C = 12
        self.register_buffer("scale_d", torch.ones(6))
        self.register_buffer("scale_r", torch.ones(6))
        if self.cfg.in_ln:
            self.in_ln = nn.LayerNorm(self.C)
        else:
            self.in_ln = nn.Identity()
        self.gru = nn.ModuleList(
            nn.GRU(self.C if i == 0 else 2 * self.cfg.h_gru, self.cfg.h_gru,
                   batch_first=True, bidirectional=True)
            for i in range(self.cfg.n_layers))
        self.attn = nn.Sequential(nn.Linear(2 * self.cfg.h_gru, self.cfg.attn), nn.Tanh(),
                                  nn.Linear(self.cfg.attn, 1))
        pooled = 2 * self.cfg.h_gru * self.cfg.pool_factor
        layers = []
        dim = pooled
        for index in range(self.cfg.n_mlp):
            layers += [nn.Linear(dim, self.cfg.h_mlp), nn.GELU(approximate="tanh"),
                       nn.Dropout(self.cfg.drop)]
            dim = self.cfg.h_mlp
        self.mlp = nn.Sequential(*layers)
        self.ln = nn.LayerNorm(self.cfg.h_mlp)
        self.head = nn.Sequential(
            nn.Linear(self.cfg.h_mlp, self.cfg.h_head), nn.GELU(approximate="tanh"),
            nn.Dropout(self.cfg.drop_head),
            nn.Linear(self.cfg.h_head, n_cls))

    def prep(self, R):
        d = R[:, 1:] - R[:, :-1]
        r = R[:, 1:] - R[:, 1:].mean(1, keepdim=True)
        return torch.cat([d / self.scale_d, r / self.scale_r], 2)

    def forward(self, R):
        x = self.in_ln(self.prep(R))
        for index, layer in enumerate(self.gru):
            out, _ = layer(x)
            x = out if index == 0 else x + out          # residual between stacked layers
        hidden = x
        # ---- pooling
        weight = F.softmax(self.attn(hidden), dim=1)
        parts = [(hidden * weight).sum(1)]
        if self.cfg.pool == "multi":
            parts.append(hidden.mean(1))
            parts.append(hidden.amax(1))
        pooled = torch.cat(parts, 1)
        return self.head(self.ln(self.mlp(pooled)))


def model_params(cfg: Config, n_cls: int = 6, w: int = 40) -> int:
    return sum(p.numel() for p in TapNetV13(n_cls=n_cls, w=w, cfg=cfg).parameters())


# ----------------------------------------------------------------------------- Muon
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


def augment(R, sigma, cfg: Config, p: float = 0.7):
    batch = R.shape[0]
    device = R.device
    mean = R.mean(1, keepdim=True)
    gain = torch.exp(torch.empty(batch, 1, 1, device=device).uniform_(
        math.log(cfg.gain[0]), math.log(cfg.gain[1])))
    out = mean + (R - mean) * gain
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


def lr_mult(step, total, warm=100):
    if step < warm:
        return (step + 1) / warm
    return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


# ----------------------------------------------------------------------------- data
class Data:
    def __init__(self, cache, indices, device, verbose=False):
        arrays = cache["arrays"]
        self.R = torch.from_numpy(arrays["imu"][indices]).to(device)
        self.y = torch.from_numpy(arrays["y"][indices]).to(device)
        self.kind = [str(k) for k in np.asarray(arrays["kind"])[np.asarray(indices)]]
        self.n = len(indices)
        self.device = device
        diff = (self.R[:, 1:] - self.R[:, :-1]).reshape(-1, 6)
        self.sigma = (1.4826 * diff.abs().median(0).values / math.sqrt(2)).clamp_min(1e-6)
        if verbose:
            print(f"    data: {self.n} windows, {sum(1 for k in self.kind if k == 'reject')} rejects, "
                  f"{sum(1 for k in self.kind if k == 'silence')} silence")

    def batch(self, index):
        return self.R[index], self.y[index]


class Sampler:
    """Class-balanced; inside `none` the silence/reject split is configurable (None = natural)."""

    def __init__(self, y, n_cls, generator, none_share=0.35, kind=None,
                 silence_share_of_none=None):
        counts = torch.bincount(y, minlength=n_cls).float()
        share = torch.full((n_cls,), (1 - none_share) / max(1, n_cls - 1), device=y.device)
        share[0] = none_share
        share[counts == 0] = 0
        weight = (share / counts.clamp_min(1))[y]
        if kind is not None:
            none = y == 0
            is_reject = torch.tensor([k == "reject" for k in kind], device=y.device)
            reject = none & is_reject
            silence = none & ~is_reject
            if reject.any() and silence.any():
                if silence_share_of_none is None:
                    silence_share_of_none = float(silence.sum()) / float(none.sum())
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
    model = TapNetV13(n_cls=n_cls, w=train.R.shape[1] - 1, cfg=cfg).to(device)
    with torch.no_grad():
        x = model.prep(train.R)
        model.scale_d.copy_(x[..., :6].reshape(-1, 6).std(0).clamp_min(1e-5))
        model.scale_r.copy_(x[..., 6:].reshape(-1, 6).std(0).clamp_min(1e-5))
    generator = torch.Generator(device=train.device).manual_seed(seed)
    sampler = Sampler(train.y, n_cls, generator, cfg.none_share, kind=train.kind,
                      silence_share_of_none=cfg.silence_share_of_none)
    muon = [p for layer in model.gru for p in (layer.weight_hh_l0, layer.weight_hh_l0_reverse)]
    muon += [model.mlp[0].weight]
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
              f"{cfg.macs(n_cls, train.R.shape[1] - 1) / 1e6:.2f}M MACs | {cfg.label()}")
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
            for key, value in (("val_bal", "balanced_accuracy"), ("val_f1", "macro_f1"),
                               ("val_tap", "tap_accuracy"), ("val_none", "reject_accuracy")):
                history[key].append(metrics[value])
            key = (metrics["balanced_accuracy"], 0.0)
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
