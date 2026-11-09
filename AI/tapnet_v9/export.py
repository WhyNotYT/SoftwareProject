"""Export the trained hybrid model for Unity + a NumPy reference forward.

The .bytes file is a sequence of little-endian arrays, each prefixed with an
int32 element count.  C# reads them in the order listed in `export_bytes`.
"""

from __future__ import annotations

import json
import os
import struct
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from . import model as M

VERSION = 9
CFG_LEN = 18


def _arr(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def _f32(x) -> np.ndarray:
    return _arr(x).ravel()


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def _layernorm(x, w, b, eps=1e-5):
    mu = x.mean()
    var = ((x - mu) ** 2).mean()
    return (x - mu) / np.sqrt(var + eps) * w + b


def _gru(x: np.ndarray, Wih, Whh, bih, bhh, H: int) -> np.ndarray:
    T = x.shape[0]
    h = np.zeros(H, np.float32)
    out = np.zeros((T, H), np.float32)
    for t in range(T):
        gi = Wih @ x[t] + bih
        gh = Whh @ h + bhh
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h = (1 - z) * n + z * h
        out[t] = h
    return out


def np_forward(raw: np.ndarray, P: dict, cfg: dict) -> np.ndarray:
    """Reference forward, exactly what TapNet.cs does.  raw: (W+1, 6) float32."""
    raw = np.asarray(raw, np.float32)
    W = int(cfg["W"])
    pool = int(cfg["pool"])
    d = raw[1:] - raw[:-1]
    x = d / P["scale_d"]
    if cfg["use_raw"]:
        r = raw[1:] - raw[1:].mean(0)
        x = np.concatenate([x, r / P["scale_r"]], 1)
    feats = []
    if cfg["use_gru"]:
        H = int(cfg["h_gru"])
        hf = _gru(x, P["gru_wih_f"], P["gru_whh_f"], P["gru_bih_f"], P["gru_bhh_f"], H)
        if cfg["bidir"]:
            hb = _gru(x[::-1], P["gru_wih_b"], P["gru_whh_b"], P["gru_bih_b"], P["gru_bhh_b"], H)[::-1]
            h = np.concatenate([hf, hb], 1)
        else:
            h = hf
        e = np.tanh(h @ P["attn_w"].T + P["attn_b"]) @ P["attn_v"] + P["attn_bv"]
        a = _softmax(e)
        g = (h * a[:, None]).sum(0)
        feats.append(g)
    if cfg["use_mlp"]:
        # PyTorch avg_pool1d on (B, C, W) keeps channels first: flatten is channel-major (C, W/pool)
        xp = x.reshape(W // pool, pool, x.shape[1]).mean(1).T.reshape(-1)
        m = _gelu(P["mlp_w1"] @ xp + P["mlp_b1"])
        m = _gelu(P["mlp_w2"] @ m + P["mlp_b2"])
        feats.append(m)
    z = np.concatenate(feats) if len(feats) > 1 else feats[0]
    z = _layernorm(z, P["ln_w"], P["ln_b"])
    z = _gelu(P["head_w1"] @ z + P["head_b1"])
    return P["head_w2"] @ z + P["head_b2"]


def model_arrays(model: nn.Module, cfg: dict) -> dict:
    """Ordered float32 arrays in exactly the order C# expects."""
    P = {}
    P["scale_d"] = _arr(model.scale_d)
    P["scale_r"] = _arr(model.scale_r)
    if cfg["use_gru"]:
        g = model.gru
        P["gru_wih_f"] = _arr(g.weight_ih_l0)
        P["gru_whh_f"] = _arr(g.weight_hh_l0)
        P["gru_bih_f"] = _arr(g.bias_ih_l0)
        P["gru_bhh_f"] = _arr(g.bias_hh_l0)
        if cfg["bidir"]:
            P["gru_wih_b"] = _arr(g.weight_ih_l0_reverse)
            P["gru_whh_b"] = _arr(g.weight_hh_l0_reverse)
            P["gru_bih_b"] = _arr(g.bias_ih_l0_reverse)
            P["gru_bhh_b"] = _arr(g.bias_hh_l0_reverse)
        P["attn_w"] = _arr(model.attn[0].weight)
        P["attn_b"] = _arr(model.attn[0].bias)
        P["attn_v"] = _arr(model.attn[2].weight).reshape(-1)
        P["attn_bv"] = _arr(model.attn[2].bias).reshape(-1)
    if cfg["use_mlp"]:
        P["mlp_w1"] = _arr(model.mlp[0].weight)
        P["mlp_b1"] = _arr(model.mlp[0].bias)
        P["mlp_w2"] = _arr(model.mlp[3].weight)
        P["mlp_b2"] = _arr(model.mlp[3].bias)
    P["ln_w"] = _arr(model.head[0].weight)
    P["ln_b"] = _arr(model.head[0].bias)
    P["head_w1"] = _arr(model.head[1].weight)
    P["head_b1"] = _arr(model.head[1].bias)
    P["head_w2"] = _arr(model.head[4].weight)
    P["head_b2"] = _arr(model.head[4].bias)
    return P


ARRAY_ORDER = ["cfg", "scale_d", "scale_r",
               "gru_wih_f", "gru_whh_f", "gru_bih_f", "gru_bhh_f", "gru_wih_b", "gru_whh_b", "gru_bih_b", "gru_bhh_b",
               "attn_w", "attn_b", "attn_v", "attn_bv",
               "mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2",
               "ln_w", "ln_b", "head_w1", "head_b1", "head_w2", "head_b2"]


def export_bytes(model: nn.Module, cfg: dict, classes: list[str], W: int, peak_run: float, peak_floor: float,
                 model_thr: float, out_path: str, parity_path: Optional[str] = None,
                 parity_x: Optional[np.ndarray] = None) -> dict:
    P = model_arrays(model, cfg)
    cfg_f = np.array([VERSION, D.FS, W, cfg.get("delay_ms", 60.0), int(round(D.COOL_S * 1000)), model_thr,
                      len(classes), peak_run, peak_floor, int(cfg.get("use_raw", True)), int(cfg.get("bidir", True)),
                      int(cfg.get("pool", 2)), int(cfg.get("h_gru", 0)), int(cfg.get("h_mlp", 0)),
                      int(cfg.get("h_head", 128)), int(cfg.get("attn", 32)), int(cfg.get("use_gru", True)),
                      int(cfg.get("use_mlp", True))], np.float32)
    data = {"cfg": cfg_f}
    data.update(P)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        for k in ARRAY_ORDER:
            if k not in data:
                continue
            a = _f32(data[k])
            f.write(struct.pack("<i", a.size))
            f.write(a.tobytes())
    info = dict(path=out_path, size=os.path.getsize(out_path), arrays={k: int(_f32(v).size) for k, v in data.items()})
    if parity_x is not None:
        fcfg = dict(W=W, pool=cfg.get("pool", 2), use_raw=cfg.get("use_raw", True),
                    use_gru=cfg.get("use_gru", True), use_mlp=cfg.get("use_mlp", True),
                    bidir=cfg.get("bidir", True), h_gru=cfg.get("h_gru", 0))
        with torch.no_grad():
            model.eval()
            xt = torch.from_numpy(np.ascontiguousarray(parity_x)).to(next(model.parameters()).device)
            ref = M.predict_logits(model, xt).cpu().numpy()
        err = 0.0
        for i in range(len(parity_x)):
            got = np_forward(parity_x[i], P, fcfg)
            err = max(err, float(np.abs(got - ref[i]).max()))
        info["parity_max_abs"] = err
        if parity_path:
            nvec = min(16, len(parity_x))
            vec = dict(input=parity_x[0].astype(float).tolist(), logits=ref[0].astype(float).tolist(),
                       inputs=parity_x[:nvec].astype(float).tolist(), logits_all=ref[:nvec].astype(float).tolist(),
                       logits_np=np_forward(parity_x[0], P, fcfg).astype(float).tolist(),
                       classes=classes, fs=D.FS, window=W, samples_needed=W + 1)
            with open(parity_path, "w") as f:
                json.dump(vec, f, indent=1)
    return info


def export_meta(path: str, classes: list[str], cfg: dict, W: int, peak_run: float, peak_floor: float,
                model_thr: float, metrics: dict, info: dict):
    n_params = int(metrics.get("params", 0))
    meta = dict(
        version=VERSION, classes=classes, fs=D.FS, window=W, samples_needed=W + 1,
        delay_ms=cfg.get("delay_ms", 60.0), delay_range_ms=[D.DELAY_LO_MS, D.DELAY_HI_MS], cooldown_ms=int(round(D.COOL_S * 1000)),
        model_threshold=model_thr, peak_threshold=peak_run, peak_floor=peak_floor,
        channels=["ax", "ay", "az", "gx", "gy", "gz"], units="accel g, gyro rad/s", dtype="float32",
        architecture=("BiGRU(attention) + MLP(fusion) + MLP head" if cfg.get("use_gru") and cfg.get("use_mlp")
                      else "BiGRU(attention) + MLP head" if cfg.get("use_gru") else "MLP"),
        h_gru=cfg.get("h_gru", 0), h_mlp=cfg.get("h_mlp", 0), h_head=cfg.get("h_head", 0), attn=cfg.get("attn", 0),
        bidir=cfg.get("bidir", True), pool=cfg.get("pool", 2), use_raw=cfg.get("use_raw", True),
        preprocessing=("W+1 raw ZOH samples ending at impact+delay -> d=R[1:]-R[:-1], r=R[1:]-mean(R[1:]); "
                       "x=concat(d/scale_d, r/scale_r); BiGRU over time with attention pooling; MLP over "
                       "average-pooled x; LayerNorm+MLP fusion; softmax"),
        array_order=[k for k in ARRAY_ORDER if k == "cfg" or k in info.get("arrays", {})],
        n_params=n_params, macs_per_window=metrics.get("macs", 0),
        training=metrics.get("training", {}),
    )
    with open(path, "w") as f:
        json.dump(meta, f, indent=1)
    return meta
