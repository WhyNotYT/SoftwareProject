"""Export the trained model for the NumPy/CPU inference path and provide the reference forward.

The exported file is a `.npz` with the weights plus a JSON sidecar with everything the runtime
needs (classes, scales, window definition, feature constants, thresholds, metrics).  The forward
below is the single implementation the live server uses, so training and inference cannot drift
apart through a second re-implementation.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from . import data as D
from . import features as FEAT
from . import model as M


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def _layernorm(x, weight, bias, eps=1e-5):
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _gru(sequence, wih, whh, bih, bhh):
    """sequence (T, D) -> (T, H) hidden states, PyTorch gate order (r, z, n)."""
    hidden_size = whh.shape[0] // 3
    hidden = np.zeros(hidden_size, np.float32)
    out = np.zeros((sequence.shape[0], hidden_size), np.float32)
    for t in range(sequence.shape[0]):
        gi = wih @ sequence[t] + bih
        gh = whh @ hidden + bhh
        r = _sigmoid(gi[:hidden_size] + gh[:hidden_size])
        z = _sigmoid(gi[hidden_size:2 * hidden_size] + gh[hidden_size:2 * hidden_size])
        n = np.tanh(gi[2 * hidden_size:] + r * gh[2 * hidden_size:])
        hidden = (1 - z) * n + z * hidden
        out[t] = hidden
    return out


def _branch(sequence, arrays, prefix):
    forward = _gru(sequence, arrays[f"{prefix}_wih_f"], arrays[f"{prefix}_whh_f"],
                   arrays[f"{prefix}_bih_f"], arrays[f"{prefix}_bhh_f"])
    backward = _gru(sequence[::-1], arrays[f"{prefix}_wih_b"], arrays[f"{prefix}_whh_b"],
                    arrays[f"{prefix}_bih_b"], arrays[f"{prefix}_bhh_b"])[::-1]
    hidden = np.concatenate([forward, backward], axis=1)
    energy = np.tanh(hidden @ arrays[f"{prefix}_attn_w"].T + arrays[f"{prefix}_attn_b"])
    energy = energy @ arrays[f"{prefix}_attn_v"] + arrays[f"{prefix}_attn_bv"]
    weight = _softmax(energy.ravel())
    return (hidden * weight[:, None]).sum(0)


def arrays_for(model: M.TapNetV10) -> dict:
    cfg = model.cfg
    out = {"scale_imu": model.scale_imu.detach().cpu().numpy().astype(np.float32),
           "scale_mic": model.scale_mic.detach().cpu().numpy().astype(np.float32)}
    for name, branch in (("imu", getattr(model, "imu", None)), ("mic", getattr(model, "mic", None))):
        if branch is None:
            continue
        out[f"{name}_wih_f"] = branch.gru.weight_ih_l0.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_whh_f"] = branch.gru.weight_hh_l0.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_bih_f"] = branch.gru.bias_ih_l0.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_bhh_f"] = branch.gru.bias_hh_l0.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_wih_b"] = branch.gru.weight_ih_l0_reverse.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_whh_b"] = branch.gru.weight_hh_l0_reverse.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_bih_b"] = branch.gru.bias_ih_l0_reverse.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_bhh_b"] = branch.gru.bias_hh_l0_reverse.detach().cpu().numpy().astype(np.float32)
        linear, tanh, value = branch.attn[0], branch.attn[1], branch.attn[2]
        out[f"{name}_attn_w"] = linear.weight.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_attn_b"] = linear.bias.detach().cpu().numpy().astype(np.float32)
        out[f"{name}_attn_v"] = value.weight.detach().cpu().numpy().ravel().astype(np.float32)
        out[f"{name}_attn_bv"] = value.bias.detach().cpu().numpy().astype(np.float32)
    out["ln_w"] = model.head[0].weight.detach().cpu().numpy().astype(np.float32)
    out["ln_b"] = model.head[0].bias.detach().cpu().numpy().astype(np.float32)
    out["head_w1"] = model.head[1].weight.detach().cpu().numpy().astype(np.float32)
    out["head_b1"] = model.head[1].bias.detach().cpu().numpy().astype(np.float32)
    out["head_w2"] = model.head[4].weight.detach().cpu().numpy().astype(np.float32)
    out["head_b2"] = model.head[4].bias.detach().cpu().numpy().astype(np.float32)
    return out


def forward(imu_feat: np.ndarray, mic_feat: np.ndarray, arrays: dict, cfg: dict) -> np.ndarray:
    """One event -> probabilities.  imu_feat (10,168), mic_feat (32,64)."""
    parts = []
    if cfg["use_imu"]:
        x = np.asarray(imu_feat, np.float32) / arrays["scale_imu"]
        if not cfg.get("imu_phase", True):
            x = x.copy()
            x[:, 24 + 48:] = 0.0
        parts.append(_branch(x, arrays, "imu"))
    if cfg["use_mic"]:
        parts.append(_branch(np.asarray(mic_feat, np.float32) / arrays["scale_mic"], arrays, "mic"))
    z = np.concatenate(parts) if len(parts) > 1 else parts[0]
    z = _layernorm(z, arrays["ln_w"], arrays["ln_b"])
    z = _gelu(arrays["head_w1"] @ z + arrays["head_b1"])
    logits = arrays["head_w2"] @ z + arrays["head_b2"]
    return _softmax(logits)


def save(model: M.TapNetV10, path: str, meta_path: str, classes, extra: dict | None = None,
         parity_inputs=None) -> dict:
    cfg = model.cfg
    arrays = arrays_for(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **arrays)
    meta = dict(
        version=10, task="taps", classes=list(classes),
        config=dict(use_imu=cfg.use_imu, use_mic=cfg.use_mic, imu_phase=cfg.imu_phase,
                    h_gru=cfg.h_gru, attn=cfg.attn, h_head=cfg.h_head, drop=cfg.drop),
        window=dict(fs=D.FS, imu_pre_ms=D.IMU_PRE_MS, imu_post_ms=D.IMU_POST_MS,
                    imu_samples=D.IMU_N, mic_post_ms=D.MIC_POST_MS,
                    mic_samples_needed=int(round(D.MIC_POST_MS / 1000.0 * D.MIC_RATE)),
                    mic_rate=D.MIC_RATE,
                    mic_samples_for_features=FEAT.MIC_NFFT + (FEAT.MIC_T - 1) * FEAT.MIC_HOP),
        features=dict(imu_dim=FEAT.IMU_DIM, mic_dim=FEAT.MIC_DIM, imu_t=FEAT.IMU_T, mic_t=FEAT.MIC_T,
                      imu_frame=FEAT.IMU_FRAME, imu_stft_n=FEAT.IMU_STFT_N, imu_bins=FEAT.IMU_BINS,
                      mic_nfft=FEAT.MIC_NFFT, mic_hop=FEAT.MIC_HOP, mic_bands=FEAT.MIC_BANDS,
                      mic_fmin=FEAT.MIC_FMIN, mic_fmax=FEAT.MIC_FMAX,
                      preemphasis=FEAT.PREEMPHASIS, mic_norm=FEAT.MIC_NORM,
                      floor_percentile=FEAT.FLOOR_PERCENTILE,
                      floor_min_counts=FEAT.FLOOR_MIN_COUNTS,
                      window_rms_min_counts=FEAT.WINDOW_RMS_MIN_COUNTS),
        params=int(sum(p.numel() for p in model.parameters())), macs=int(cfg.macs()),
        classes_tap_from=0, note="classes are all accepted taps; there is no reject class",
    )
    if extra:
        meta.update(extra)
    parity = None
    if parity_inputs is not None:
        imu_feat, mic_feat, reference = parity_inputs
        error = 0.0
        for index in range(len(imu_feat)):
            got = forward(imu_feat[index], mic_feat[index], arrays, meta["config"])
            error = max(error, float(np.abs(got - reference[index]).max()))
        parity = error
        meta["parity_max_abs"] = error
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=1, default=_json_default)
    return dict(meta=meta, parity=parity)


def load(path: str, meta_path: str):
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    return arrays, meta
