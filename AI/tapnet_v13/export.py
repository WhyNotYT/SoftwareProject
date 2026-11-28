"""Export TapNet v13 for the NumPy server and Unity.

Array order in the `.bytes` file (per array an int32 count then float32 data):
    cfg[22], scale_d[6], scale_r[6],
    per GRU layer i (n_layers): gru{i}_wih_f, gru{i}_whh_f, gru{i}_bih_f, gru{i}_bhh_f,
                                 gru{i}_wih_b, gru{i}_whh_b, gru{i}_bih_b, gru{i}_bhh_b,
    in_ln_w[12], in_ln_b[12] (or ones/zeros when in_ln is off),
    attn_w, attn_b, attn_v, attn_bv,
    mlp_w{i}, mlp_b{i} per MLP layer,
    ln_w, ln_b, head_w1, head_b1, head_w2, head_b2

cfg[22] = {13, Fs, W, DELAY_MS, COOL_MS, MODEL_THR, NCLS, PEAK_RUN, PEAK_FLOOR,
           H_GRU, N_LAYERS, POOL(1=multi,0=attn), H_MLP, N_MLP, H_HEAD, ATTN,
           PRE_MS, POST_MS, GRID_N, USE_RAW, BIDIR, ACCEPT_FROM, IN_LN}
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import torch

from tapnet_v11 import data as D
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
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _gru(sequence, wih, whh, bih, bhh):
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


def arrays_for(model: M.TapNetV13) -> dict:
    cfg = model.cfg
    out = {
        "scale_d": model.scale_d.detach().cpu().numpy().astype(np.float32),
        "scale_r": model.scale_r.detach().cpu().numpy().astype(np.float32),
        "attn_w": model.attn[0].weight.detach().cpu().numpy().astype(np.float32),
        "attn_b": model.attn[0].bias.detach().cpu().numpy().astype(np.float32),
        "attn_v": model.attn[2].weight.detach().cpu().numpy().ravel().astype(np.float32),
        "attn_bv": model.attn[2].bias.detach().cpu().numpy().astype(np.float32),
        "ln_w": model.ln.weight.detach().cpu().numpy().astype(np.float32),
        "ln_b": model.ln.bias.detach().cpu().numpy().astype(np.float32),
        "head_w1": model.head[0].weight.detach().cpu().numpy().astype(np.float32),
        "head_b1": model.head[0].bias.detach().cpu().numpy().astype(np.float32),
        "head_w2": model.head[3].weight.detach().cpu().numpy().astype(np.float32),
        "head_b2": model.head[3].bias.detach().cpu().numpy().astype(np.float32),
    }
    if isinstance(model.in_ln, torch.nn.LayerNorm):
        out["in_ln_w"] = model.in_ln.weight.detach().cpu().numpy().astype(np.float32)
        out["in_ln_b"] = model.in_ln.bias.detach().cpu().numpy().astype(np.float32)
    else:
        out["in_ln_w"] = np.ones(12, np.float32)
        out["in_ln_b"] = np.zeros(12, np.float32)
    for index, layer in enumerate(model.gru):
        for tag, weight in (("wih_f", "weight_ih_l0"), ("whh_f", "weight_hh_l0"),
                            ("bih_f", "bias_ih_l0"), ("bhh_f", "bias_hh_l0"),
                            ("wih_b", "weight_ih_l0_reverse"), ("whh_b", "weight_hh_l0_reverse"),
                            ("bih_b", "bias_ih_l0_reverse"), ("bhh_b", "bias_hh_l0_reverse")):
            out[f"gru{index}_{tag}"] = getattr(layer, weight).detach().cpu().numpy().astype(np.float32)
    index = 0
    for module in model.mlp:
        if isinstance(module, torch.nn.Linear):
            out[f"mlp_w{index}"] = module.weight.detach().cpu().numpy().astype(np.float32)
            out[f"mlp_b{index}"] = module.bias.detach().cpu().numpy().astype(np.float32)
            index += 1
    return out


def forward(window: np.ndarray, arrays: dict, meta: dict) -> np.ndarray:
    """One event -> probabilities. window: (GRID_N, 6) raw (accel g, gyro rad/s)."""
    window = np.asarray(window, np.float32)
    cfg = meta["config"]
    d = window[1:] - window[:-1]
    r = window[1:] - window[1:].mean(0)
    x = np.concatenate([d / arrays["scale_d"], r / arrays["scale_r"]], axis=1)
    if cfg.get("in_ln", 1):
        x = _layernorm(x, arrays["in_ln_w"], arrays["in_ln_b"])

    for index in range(cfg["n_layers"]):
        hf = _gru(x, arrays[f"gru{index}_wih_f"], arrays[f"gru{index}_whh_f"],
                  arrays[f"gru{index}_bih_f"], arrays[f"gru{index}_bhh_f"])
        hb = _gru(x[::-1], arrays[f"gru{index}_wih_b"], arrays[f"gru{index}_whh_b"],
                  arrays[f"gru{index}_bih_b"], arrays[f"gru{index}_bhh_b"])[::-1]
        out = np.concatenate([hf, hb], axis=1)
        x = out if index == 0 else x + out
    hidden = x

    energy = np.tanh(hidden @ arrays["attn_w"].T + arrays["attn_b"])
    energy = energy @ arrays["attn_v"] + arrays["attn_bv"]
    weight = _softmax(energy.ravel())
    parts = [(hidden * weight[:, None]).sum(0)]
    if cfg["pool"] == 1:
        parts.append(hidden.mean(0))
        parts.append(hidden.max(0))
    z = np.concatenate(parts)
    for index in range(cfg["n_mlp"]):
        z = _gelu(arrays[f"mlp_w{index}"] @ z + arrays[f"mlp_b{index}"])
    z = _layernorm(z, arrays["ln_w"], arrays["ln_b"])
    z = _gelu(arrays["head_w1"] @ z + arrays["head_b1"])
    return _softmax(arrays["head_w2"] @ z + arrays["head_b2"])


def layout(meta: dict) -> list[str]:
    cfg = meta["config"]
    order = ["cfg", "scale_d", "scale_r", "in_ln_w", "in_ln_b"]
    for i in range(cfg["n_layers"]):
        order += [f"gru{i}_wih_f", f"gru{i}_whh_f", f"gru{i}_bih_f", f"gru{i}_bhh_f",
                  f"gru{i}_wih_b", f"gru{i}_whh_b", f"gru{i}_bih_b", f"gru{i}_bhh_b"]
    order += ["attn_w", "attn_b", "attn_v", "attn_bv"]
    order += [f"mlp_w{i}" for i in range(cfg["n_mlp"])] + [f"mlp_b{i}" for i in range(cfg["n_mlp"])]
    order += ["ln_w", "ln_b", "head_w1", "head_b1", "head_w2", "head_b2"]
    return order


def save(model: M.TapNetV13, path: str, meta_path: str, classes, extra: dict | None = None,
         parity_windows=None) -> dict:
    cfg = model.cfg
    arrays = arrays_for(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **arrays)
    meta = dict(
        version=13, task="taps_imu", classes=list(classes),
        config=dict(h_gru=cfg.h_gru, n_layers=cfg.n_layers, pool=1 if cfg.pool == "multi" else 0,
                    h_mlp=cfg.h_mlp, n_mlp=cfg.n_mlp, h_head=cfg.h_head, attn=cfg.attn,
                    in_ln=int(cfg.in_ln), drop=cfg.drop, drop_head=cfg.drop_head,
                    silence_share_of_none=cfg.silence_share_of_none),
        window=dict(fs=D.FS, pre_ms=D.PRE_MS, post_ms=D.POST_MS, samples=D.GRID_N,
                    grid_samples_per_s=D.FS),
        preprocessing="raw 41x6 window -> d, r=window-mean -> /scale -> in-LayerNorm -> "
                      "stacked BiGRU (residual) -> attn(+mean+max) pooling -> MLP -> LayerNorm -> head",
        params=int(sum(p.numel() for p in model.parameters())),
        macs=int(cfg.macs(len(classes), D.GRID_N - 1)),
        accept_from=int(D.TAP0),
    )
    if extra:
        meta.update(extra)
    parity = None
    if parity_windows is not None:
        windows, reference = parity_windows
        error = 0.0
        for index in range(len(windows)):
            got = forward(windows[index], arrays, meta)
            error = max(error, float(np.abs(got - reference[index]).max()))
        parity = error
        meta["parity_max_abs"] = error
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=1, default=_json_default)
    return dict(meta=meta, parity=parity)


def load(path, meta_path):
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    return arrays, meta


def export_bytes(arrays: dict, meta: dict, out_path: str, peak_run: float = 250.0,
                 peak_floor: float = 100.0, model_thr: float = 0.50,
                 delay_ms: float = 50.0, cooldown_ms: int = 300) -> dict:
    cfg = meta["config"]
    cfg_f = np.array([13, D.FS, D.GRID_N - 1, delay_ms, cooldown_ms, model_thr,
                      len(meta["classes"]), peak_run, peak_floor, cfg["h_gru"], cfg["n_layers"],
                      cfg["pool"], cfg["h_mlp"], cfg["n_mlp"], cfg["h_head"], cfg["attn"],
                      D.PRE_MS, D.POST_MS, D.GRID_N, 1, 1, int(meta.get("accept_from", 1)),
                      cfg.get("in_ln", 1)], np.float32)
    data = {"cfg": cfg_f}
    data.update(arrays)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as handle:
        for key in layout(meta):
            a = np.ascontiguousarray(data[key], np.float32)
            handle.write(struct.pack("<i", a.size))
            handle.write(a.tobytes())
    return dict(path=out_path, size=os.path.getsize(out_path),
                arrays={k: int(np.asarray(v).size) for k, v in data.items()})
