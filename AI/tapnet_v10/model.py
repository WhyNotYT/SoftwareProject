"""TapNet v10 (taps + rejects) — model, augmentation and training.

Two GRU branches because the two streams have different lengths (the dumps only provide 100 ms of
IMU but 400 ms of audio):

    IMU (10 frames x 168) -> BiGRU(32) -> attention pool -> 64
    mic (32 frames x  64) -> BiGRU(32) -> attention pool -> 64
    concat 128 -> LayerNorm -> Linear(128) -> GELU -> Dropout -> Linear(6)

≈ 76 k parameters, ≈ 1.0 M MACs per event (v9: 160 k / 2.58 M).

Feature-space augmentation (the features are cached, so augmentation must not need the raw signal):

    IMU gain            jerk * g, log-magnitude + log(g)               (0.5 … 1.6x)
    IMU noise           Gaussian on the jerk stack, scaled by the measured per-channel sigma
    mic channel gain    log-power of one channel + 2 ln(g)             (±1.5 dB, keeps the ILD cue)
    mic room noise      add u ~ U(0.1,10) to each band's normalised power, coherence * P/(P+u)
    mic time shift      roll the mic frame sequence by ±1 frame (±10 ms)
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import features as FEAT


# ----------------------------------------------------------------------------- config
@dataclass
class Config:
    name: str = "fused"
    use_imu: bool = True
    use_mic: bool = True
    imu_phase: bool = True          # False -> zero the cos/sin groups (ablation)
    h_gru: int = 32
    attn: int = 16
    h_head: int = 128
    drop: float = 0.3
    epochs: int = 60
    steps: int = 100
    batch: int = 256
    lr_adam: float = 2e-3
    lr_muon: float = 0.02
    wd: float = 0.1
    ls: float = 0.05
    ema: float = 0.995
    aug_gain: tuple = (0.5, 1.6)
    aug_mic_gain_db: float = 1.5
    aug_noise: float = 1.0
    aug_shift: int = 1
    aug_p: float = 0.7

    def macs(self, n_cls=6):
        total = 0
        if self.use_imu:
            total += FEAT.IMU_T * 3 * self.h_gru * (FEAT.IMU_DIM + self.h_gru) * 2
            total += FEAT.IMU_T * 2 * self.h_gru * self.attn
        if self.use_mic:
            total += FEAT.MIC_T * 3 * self.h_gru * (FEAT.MIC_DIM + self.h_gru) * 2
            total += FEAT.MIC_T * 2 * self.h_gru * self.attn
        width = 2 * self.h_gru * (int(self.use_imu) + int(self.use_mic))
        total += width * self.h_head + self.h_head * n_cls
        return total


# ----------------------------------------------------------------------------- model
class Branch(nn.Module):
    """One encoder: BiGRU + attention pooling."""

    def __init__(self, dim: int, h: int, attn: int):
        super().__init__()
        self.gru = nn.GRU(dim, h, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(2 * h, attn), nn.Tanh(), nn.Linear(attn, 1))

    def forward(self, x):
        hidden, _ = self.gru(x)
        weight = F.softmax(self.attn(hidden), dim=1)
        return (hidden * weight).sum(1)


class TapNetV10(nn.Module):
    def __init__(self, n_cls: int = 6, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg or Config()
        self.n_cls = n_cls
        self.register_buffer("scale_imu", torch.ones(FEAT.IMU_DIM))
        self.register_buffer("scale_mic", torch.ones(FEAT.MIC_DIM))
        if self.cfg.use_imu:
            self.imu = Branch(FEAT.IMU_DIM, self.cfg.h_gru, self.cfg.attn)
        if self.cfg.use_mic:
            self.mic = Branch(FEAT.MIC_DIM, self.cfg.h_gru, self.cfg.attn)
        width = 2 * self.cfg.h_gru * (int(self.cfg.use_imu) + int(self.cfg.use_mic))
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, self.cfg.h_head), nn.GELU(), nn.Dropout(self.cfg.drop),
            nn.Linear(self.cfg.h_head, n_cls),
        )

    def forward(self, imu_feat, mic_feat):
        parts = []
        if self.cfg.use_imu:
            x = imu_feat / self.scale_imu
            if not self.cfg.imu_phase:
                x = x.clone()
                x[..., 24 + 48:] = 0.0        # keep jerk + log-magnitude, drop cos/sin
            parts.append(self.imu(x))
        if self.cfg.use_mic:
            parts.append(self.mic(mic_feat / self.scale_mic))
        return self.head(torch.cat(parts, 1) if len(parts) > 1 else parts[0])


def model_params(cfg: Config) -> int:
    return sum(p.numel() for p in TapNetV10(cfg=cfg).parameters())


# ----------------------------------------------------------------------------- Muon (from v9)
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


# ----------------------------------------------------------------------------- data access
class Features:
    """Cached feature tensors plus the augmentation that acts on them."""

    def __init__(self, cache, indices, device, cfg: Config, verbose=False):
        arrays = cache["arrays"]
        imu = arrays["imu"][indices]
        mic = arrays["mic"][indices]
        t0 = time.time()
        self.imu = torch.from_numpy(FEAT.imu_features(imu)).to(device)
        self.mic = torch.from_numpy(FEAT.mic_features(mic)).to(device)
        self.y = torch.from_numpy(arrays["y"][indices]).to(device)
        self.n = len(indices)
        self.device = device
        self.cfg = cfg
        # per-channel noise scale of the jerk group, for the noise augmentation
        jerk = self.imu[..., :24].reshape(-1, 24)
        self.jerk_sigma = (1.4826 * jerk.abs().median(0).values).clamp_min(1e-6)
        if verbose:
            print(f"    features: {self.n} files in {time.time() - t0:.2f}s "
                  f"(imu {tuple(self.imu.shape)}, mic {tuple(self.mic.shape)})")

    def batch(self, index: torch.Tensor):
        return self.imu[index], self.mic[index], self.y[index]


class Sampler:
    """Class-balanced random sampling."""

    def __init__(self, y: torch.Tensor, n_cls: int, seed: int = 0):
        self.y = y
        self.counts = torch.bincount(y, minlength=n_cls).float()
        self.n_cls = n_cls
        self.generator = torch.Generator(device=y.device).manual_seed(seed)
        self.generator_cpu = torch.Generator().manual_seed(seed)

    def batch(self, n: int):
        weight = (self.counts > 0).float()[self.y] / self.counts.clamp_min(1)[self.y]
        return torch.multinomial(weight, n, replacement=True, generator=self.generator)


def augment(imu: torch.Tensor, mic: torch.Tensor, cfg: Config, sigma: torch.Tensor):
    """Feature-space augmentation (see the module docstring). Shapes (B, T, D)."""
    batch = imu.shape[0]
    device = imu.device
    apply = (torch.rand(batch, 1, 1, device=device) < cfg.aug_p).float()

    # --- IMU gain on the jerk stack, log-magnitude shifted by log(g)
    log_lo, log_hi = math.log(cfg.aug_gain[0]), math.log(cfg.aug_gain[1])
    gain = torch.exp(torch.empty(batch, 1, 1, device=device).uniform_(log_lo, log_hi))
    imu_aug = imu.clone()
    imu_aug[..., :24] = imu[..., :24] * gain
    imu_aug[..., 24:24 + 48] = imu[..., 24:24 + 48] + torch.log(gain).clamp(min=-1.0, max=1.0)
    if cfg.aug_noise > 0:
        noise = torch.randn_like(imu_aug[..., :24]) * sigma.view(1, 1, 24) * cfg.aug_noise
        imu_aug[..., :24] = imu_aug[..., :24] + noise
    imu_aug = apply * imu_aug + (1 - apply) * imu

    # --- microphone: per-channel gain, room noise, frame shift
    mic_aug = mic.clone()
    db = cfg.aug_mic_gain_db * math.log(10) / 10.0
    channel_gain = torch.exp(torch.empty(batch, 1, 2, device=device).uniform_(-db, db))
    mic_aug[..., :16] = mic[..., :16] + 2.0 * torch.log(channel_gain[..., 0:1])
    mic_aug[..., 16:32] = mic[..., 16:32] + 2.0 * torch.log(channel_gain[..., 1:2])
    if cfg.aug_noise > 0:
        # normalised band powers are exp(logP); adding u of noise power per band
        excess = torch.empty(batch, 1, 16, device=device).uniform_(0.1, 10.0)
        power_l = torch.exp(mic[..., :16])
        power_r = torch.exp(mic[..., 16:32])
        mic_aug[..., :16] = torch.log(power_l + excess)
        mic_aug[..., 16:32] = torch.log(power_r + excess)
        shrink = power_l / (power_l + excess)
        mic_aug[..., 32:48] = mic[..., 32:48] * shrink
        mic_aug[..., 48:] = mic[..., 48:] * shrink
    if cfg.aug_shift > 0:
        for row in range(batch):
            shift = int(torch.randint(-cfg.aug_shift, cfg.aug_shift + 1, (1,)).item())
            if shift:
                mic_aug[row] = torch.roll(mic_aug[row], shifts=shift, dims=0)
    mic_aug = apply * mic_aug + (1 - apply) * mic
    return imu_aug, mic_aug


# ----------------------------------------------------------------------------- training
def lr_mult(step, total, warm=100):
    if step < warm:
        return (step + 1) / warm
    return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def class_metrics(logits: torch.Tensor, y: torch.Tensor, n_cls: int, classes=None):
    prediction = logits.argmax(1).cpu().numpy()
    truth = y.cpu().numpy()
    recall, precision = [], []
    for cls in range(n_cls):
        mask = truth == cls
        predicted = prediction == cls
        recall.append(float((prediction[mask] == cls).mean()) if mask.any() else float("nan"))
        precision.append(float((truth[predicted] == cls).mean()) if predicted.any() else float("nan"))
    loss = F.cross_entropy(logits, y, reduction="none")
    balanced = [loss[y == cls].mean().item() for cls in range(n_cls) if (y == cls).any()]
    tap = truth >= 1
    return dict(
        macro_f1=float(f1_score(truth, prediction, average="macro", zero_division=0)),
        accuracy=float((prediction == truth).mean()),
        balanced_accuracy=float(np.nanmean(recall)),
        balanced_loss=float(np.mean(balanced)),
        recall=recall, precision=precision,
        tap_accuracy=float((prediction[tap] == truth[tap]).mean()) if tap.any() else float("nan"),
        reject_accuracy=float((prediction[~tap] == 0).mean()) if (~tap).any() else float("nan"),
        prediction=prediction, truth=truth,
    )


@torch.no_grad()
def predict(model, data: "Features", batch_size: int = 1024):
    model.eval()
    outputs = []
    for start in range(0, data.n, batch_size):
        index = torch.arange(start, min(start + batch_size, data.n), device=data.device)
        imu, mic, _ = data.batch(index)
        outputs.append(model(imu, mic))
    return torch.cat(outputs)


def train_model(cfg: Config, train: "Features", val: "Features | None", n_cls: int, seed: int,
                device, log=print, verbose: bool = True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TapNetV10(n_cls=n_cls, cfg=cfg).to(device)

    # feature scales from the training set (one standard deviation per input column)
    with torch.no_grad():
        imu = train.imu.reshape(-1, FEAT.IMU_DIM)
        mic = train.mic.reshape(-1, FEAT.MIC_DIM)
        model.scale_imu.copy_(imu.std(0).clamp_min(1e-6))
        model.scale_mic.copy_(mic.std(0).clamp_min(1e-6))

    sampler = Sampler(train.y, n_cls, seed)
    muon_parameters = []
    if cfg.use_imu:
        muon_parameters.append(model.imu.gru.weight_hh_l0)
    if cfg.use_mic:
        muon_parameters.append(model.mic.gru.weight_hh_l0)
    muon_ids = {id(p) for p in muon_parameters}
    optimisers = [torch.optim.AdamW(
        [p for p in model.parameters() if id(p) not in muon_ids],
        lr=cfg.lr_adam, weight_decay=cfg.wd)]
    if muon_parameters:
        optimisers.append(Muon(muon_parameters, lr=cfg.lr_muon, weight_decay=cfg.wd))
    for optimiser in optimisers:
        for group in optimiser.param_groups:
            group["base_lr"] = group["lr"]
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.ema))

    history = dict(loss=[], val_loss=[], val_f1=[], val_bal=[], val_tap=[], val_none=[],
                   seconds=[])
    best_key, best_state, best_epoch = (-1.0, -1e9), None, cfg.epochs - 1
    total = cfg.epochs * cfg.steps
    step = 0
    if verbose:
        print(f"    model: {model_params(cfg) / 1e3:.0f}k params, {cfg.macs() / 1e6:.2f}M MACs/event"
              f" | imu {cfg.use_imu} mic {cfg.use_mic} phase {cfg.imu_phase}")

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
            imu, mic, y = train.batch(index)
            imu, mic = augment(imu, mic, cfg, train.jerk_sigma)
            loss = F.cross_entropy(model(imu, mic), y, label_smoothing=cfg.ls)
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
            history["val_loss"].append(metrics["balanced_loss"])
            history["val_f1"].append(metrics["macro_f1"])
            history["val_bal"].append(metrics["balanced_accuracy"])
            history["val_tap"].append(metrics["tap_accuracy"])
            history["val_none"].append(metrics["reject_accuracy"])
            key = (metrics["balanced_accuracy"], -metrics["balanced_loss"])
            if key > best_key:
                best_key, best_epoch = key, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
            if verbose and (epoch % 5 == 4 or epoch == cfg.epochs - 1):
                log(f"    ep {epoch + 1:3d} train {history['loss'][-1]:.3f} | "
                    f"val bal-loss {metrics['balanced_loss']:.3f} F1 {metrics['macro_f1']:.3f} "
                    f"bal-acc {metrics['balanced_accuracy']:.3f} tap {metrics['tap_accuracy']:.3f} "
                    f"none {metrics['reject_accuracy']:.3f} | {history['seconds'][-1]:.1f}s")

    output = ema.module
    if best_state is not None:
        output.load_state_dict(best_state)
    output.eval()
    return output, history, best_epoch
