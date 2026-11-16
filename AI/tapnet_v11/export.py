"""Export TapNet v11 for the NumPy/CPU inference path, with the reference forward.

`.npz` holds the weights; `.json` holds everything else a runtime needs (classes, scales, window
definition, thresholds, metrics).  `forward()` is the single implementation the server uses.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from . import data as D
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


def arrays_for(model: M.TapNetV11) -> dict:
    cfg = model.cfg
    out = {
        "scale_d": model.scale_d.detach().cpu().numpy().astype(np.float32),
        "scale_r": model.scale_r.detach().cpu().numpy().astype(np.float32),
        "gru_wih_f": model.gru.weight_ih_l0.detach().cpu().numpy().astype(np.float32),
        "gru_whh_f": model.gru.weight_hh_l0.detach().cpu().numpy().astype(np.float32),
        "gru_bih_f": model.gru.bias_ih_l0.detach().cpu().numpy().astype(np.float32),
        "gru_bhh_f": model.gru.bias_hh_l0.detach().cpu().numpy().astype(np.float32),
        "gru_wih_b": model.gru.weight_ih_l0_reverse.detach().cpu().numpy().astype(np.float32),
        "gru_whh_b": model.gru.weight_hh_l0_reverse.detach().cpu().numpy().astype(np.float32),
        "gru_bih_b": model.gru.bias_ih_l0_reverse.detach().cpu().numpy().astype(np.float32),
        "gru_bhh_b": model.gru.bias_hh_l0_reverse.detach().cpu().numpy().astype(np.float32),
        "attn_w": model.attn[0].weight.detach().cpu().numpy().astype(np.float32),
        "attn_b": model.attn[0].bias.detach().cpu().numpy().astype(np.float32),
        "attn_v": model.attn[2].weight.detach().cpu().numpy().ravel().astype(np.float32),
        "attn_bv": model.attn[2].bias.detach().cpu().numpy().astype(np.float32),
        "ln_w": model.head[0].weight.detach().cpu().numpy().astype(np.float32),
        "ln_b": model.head[0].bias.detach().cpu().numpy().astype(np.float32),
        "head_w1": model.head[1].weight.detach().cpu().numpy().astype(np.float32),
        "head_b1": model.head[1].bias.detach().cpu().numpy().astype(np.float32),
        "head_w2": model.head[4].weight.detach().cpu().numpy().astype(np.float32),
        "head_b2": model.head[4].bias.detach().cpu().numpy().astype(np.float32),
    }
    if cfg.use_mlp:
        out["mlp_w1"] = model.mlp[0].weight.detach().cpu().numpy().astype(np.float32)
        out["mlp_b1"] = model.mlp[0].bias.detach().cpu().numpy().astype(np.float32)
    return out


def forward(window: np.ndarray, arrays: dict, meta: dict) -> np.ndarray:
    """One event -> probabilities.  window: (41, 6) raw (accel g, gyro rad/s)."""
    window = np.asarray(window, np.float32)
    cfg = meta["config"]
    d = window[1:] - window[:-1]
    r = window[1:] - window[1:].mean(0)
    x = np.concatenate([d / arrays["scale_d"], r / arrays["scale_r"]], axis=1)   # (T, 12)

    forward_h = _gru(x, arrays["gru_wih_f"], arrays["gru_whh_f"], arrays["gru_bih_f"],
                     arrays["gru_bhh_f"])
    backward_h = _gru(x[::-1], arrays["gru_wih_b"], arrays["gru_whh_b"], arrays["gru_bih_b"],
                      arrays["gru_bhh_b"])[::-1]
    hidden = np.concatenate([forward_h, backward_h], axis=1)
    energy = np.tanh(hidden @ arrays["attn_w"].T + arrays["attn_b"])
    energy = energy @ arrays["attn_v"] + arrays["attn_bv"]
    weight = _softmax(energy.ravel())
    pooled = (hidden * weight[:, None]).sum(0)

    parts = [pooled]
    if cfg["use_mlp"]:
        pool = cfg["pool"]
        frames, dim = x.shape
        flat = x.reshape(frames // pool, pool, dim).mean(1).T.reshape(-1)
        parts.append(_gelu(arrays["mlp_w1"] @ flat + arrays["mlp_b1"]))
    z = np.concatenate(parts) if len(parts) > 1 else parts[0]
    z = _layernorm(z, arrays["ln_w"], arrays["ln_b"])
    z = _gelu(arrays["head_w1"] @ z + arrays["head_b1"])
    return _softmax(arrays["head_w2"] @ z + arrays["head_b2"])


def save(model: M.TapNetV11, path: str, meta_path: str, classes, extra: dict | None = None,
         parity_windows=None) -> dict:
    cfg = model.cfg
    arrays = arrays_for(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **arrays)
    meta = dict(
        version=11, task="taps_imu", classes=list(classes),
        config=dict(use_mlp=cfg.use_mlp, h_gru=cfg.h_gru, h_mlp=cfg.h_mlp, h_head=cfg.h_head,
                    attn=cfg.attn, pool=cfg.pool, drop=cfg.drop, drop_head=cfg.drop_head),
        window=dict(fs=D.FS, pre_ms=D.PRE_MS, post_ms=D.POST_MS, samples=D.GRID_N,
                    grid_samples_per_s=D.FS),
        preprocessing="raw 41x6 window (accel g, gyro rad/s) -> d, r=window-mean -> /scale -> "
                      "BiGRU+attention || avg-pool+MLP -> LayerNorm -> head -> softmax",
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


# --------------------------------------------------------------------- Unity .bytes
VERSION = 11
ARRAY_ORDER = [
    "scale_d", "scale_r",
    "gru_wih_f", "gru_whh_f", "gru_bih_f", "gru_bhh_f",
    "gru_wih_b", "gru_whh_b", "gru_bih_b", "gru_bhh_b",
    "attn_w", "attn_b", "attn_v", "attn_bv",
    "mlp_w1", "mlp_b1",
    "ln_w", "ln_b", "head_w1", "head_b1", "head_w2", "head_b2",
]


def export_bytes(arrays: dict, meta: dict, out_path: str, peak_run: float = 300.0,
                 peak_floor: float = 60.0, model_thr: float = 0.5,
                 parity_windows=None, parity_path: str | None = None) -> dict:
    """Write the Unity model file: int32 element count + float32 values, in ARRAY_ORDER.

    cfg[18] = {11, Fs, W, DELAY_MS, COOL_MS, MODEL_THR, NCLS, PEAK_RUN, PEAK_FLOOR,
               USE_RAW, BIDIR, POOL, H_GRU, H_MLP, H_HEAD, ATTN, USE_GRU, USE_MLP}
    W is the number of *prepared* frames (raw window = W+1 samples).
    """
    import struct
    cfg = meta["config"]
    win = meta["window"]
    W = int(win["samples"]) - 1
    cfg_f = np.array([VERSION, win["fs"], W, meta.get("delay_ms", 60.0),
                      int(round(meta.get("cooldown_ms", 300))), model_thr, len(meta["classes"]),
                      peak_run, peak_floor, 1, 1, cfg["pool"], cfg["h_gru"], cfg["h_mlp"],
                      cfg["h_head"], cfg["attn"], 1, int(cfg["use_mlp"])], np.float32)
    data = {"cfg": cfg_f}
    data.update({k: arrays[k] for k in ARRAY_ORDER})
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as handle:
        for key in ["cfg"] + ARRAY_ORDER:
            a = np.ascontiguousarray(data[key], np.float32)
            handle.write(struct.pack("<i", a.size))
            handle.write(a.tobytes())
    info = dict(path=out_path, size=os.path.getsize(out_path),
                arrays={k: int(np.asarray(v).size) for k, v in data.items()})
    if parity_windows is not None:
        windows, reference = parity_windows
        error = 0.0
        for index in range(len(windows)):
            got = forward(windows[index], arrays, meta)
            error = max(error, float(np.abs(got - reference[index]).max()))
        info["parity_max_abs"] = error
        if parity_path:
            n = min(16, len(windows))
            with open(parity_path, "w", encoding="utf-8") as handle:
                json.dump(dict(input=windows[0].astype(float).tolist(),
                               logits=reference[0].astype(float).tolist(),
                               inputs=windows[:n].astype(float).tolist(),
                               logits_all=reference[:n].astype(float).tolist(),
                               classes=meta["classes"], fs=win["fs"],
                               window=W, samples_needed=W + 1), handle, indent=1)
    return info


# ------------------------------------------------------------------ Unity export
UNITY_VERSION = 11
ARRAY_ORDER = ["cfg", "scale_d", "scale_r",
               "gru_wih_f", "gru_whh_f", "gru_bih_f", "gru_bhh_f",
               "gru_wih_b", "gru_whh_b", "gru_bih_b", "gru_bhh_b",
               "attn_w", "attn_b", "attn_v", "attn_bv",
               "mlp_w1", "mlp_b1",
               "ln_w", "ln_b", "head_w1", "head_b1", "head_w2", "head_b2"]


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def export_bytes(arrays: dict, meta: dict, out_path: str, peak_run: float = 300.0,
                 peak_floor: float = 40.0, model_thr: float = 0.30,
                 delay_ms: float = 60.0, cooldown_ms: int = 250) -> dict:
    """Write the Unity .bytes model: per array an int32 count then float32 data.

    cfg[18] = {11, Fs, W, DELAY_MS, COOL_MS, MODEL_THR, nClasses, PEAK_RUN, PEAK_FLOOR,
               USE_RAW, BIDIR, POOL, H_GRU, H_MLP, H_HEAD, ATTN, USE_GRU, USE_MLP}
    W is the prepped frame count (40); the raw window is W+1 = 41 samples.
    """
    import struct
    cfg = meta["config"]
    classes = meta["classes"]
    W = D.GRID_N - 1
    cfg_f = np.array([UNITY_VERSION, D.FS, W, delay_ms, cooldown_ms, model_thr, len(classes),
                      peak_run, peak_floor, 1, 1, cfg["pool"], cfg["h_gru"], cfg["h_mlp"],
                      cfg["h_head"], cfg["attn"], 1, int(cfg["use_mlp"])], np.float32)
    data = {"cfg": cfg_f}
    data.update(arrays)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as handle:
        for key in ARRAY_ORDER:
            if key not in data:
                continue
            a = _f32(data[key])
            handle.write(struct.pack("<i", a.size))
            handle.write(a.tobytes())
    return dict(path=out_path, size=os.path.getsize(out_path),
                arrays={k: int(_f32(v).size) for k, v in data.items()})


def export_unity(export_dir: str, out_path: str, peak_run: float = 300.0,
                 peak_floor: float = 40.0, model_thr: float = 0.30,
                 delay_ms: float = 60.0, cooldown_ms: int = 250) -> dict:
    """Load the npz+json written by save() and produce the Unity .bytes file."""
    arrays, meta = load(os.path.join(export_dir, "tapnet_v11.npz"),
                        os.path.join(export_dir, "tapnet_v11.json"))
    return export_bytes(arrays, meta, out_path, peak_run, peak_floor, model_thr,
                        delay_ms, cooldown_ms)
