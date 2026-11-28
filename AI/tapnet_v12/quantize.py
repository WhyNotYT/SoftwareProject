"""Quantise TapNet v12's GRU recurrence to int8 and provide the reference forward.

Why only the recurrence
-----------------------
Quantising *all* activations to int8 cost 5–7 points of accuracy: the preprocessed window `x` has 12
channels with very different magnitudes and a single per-tensor scale destroys the quiet ones.  The
**recurrent matmul `W_hh @ h`** is different: `h` lives in [-1, 1] and is re-normalised every step, so
int8 is well conditioned there.  That matmul is **84 % of the model's MACs**, so this captures most of
the speed-up while keeping the accuracy.

    R -> x (float)            input projection W_ih @ x        stays float32
        h -> h_q (int8)       recurrent  W_hh @ h_q            int8 x int8 -> int32
        gates -> h            float
    attention, MLP, LayerNorm, head                              float32

The int8 `.bytes` file is `[int32 count][payload]` records; `INT8_LAYOUT` is the order and the payload
type, mirrored by `TapNetV12Int8.cs`.
"""

from __future__ import annotations

import os
import struct

import numpy as np

from tapnet_v11 import data as D
from . import export as X

INT8_LAYOUT = [
    ("cfg", "f32"), ("s_h", "f32"), ("scale_d", "f32"), ("scale_r", "f32"),
    ("gru_wih_f", "f32"), ("gru_whh_f_q", "i8"), ("gru_whh_f_s", "f32"),
    ("gru_bih_f", "f32"), ("gru_bhh_f", "f32"),
    ("gru_wih_b", "f32"), ("gru_whh_b_q", "i8"), ("gru_whh_b_s", "f32"),
    ("gru_bih_b", "f32"), ("gru_bhh_b", "f32"),
    ("attn_w", "f32"), ("attn_b", "f32"), ("attn_v", "f32"), ("attn_bv", "f32"),
    ("mlp_w0", "f32"), ("mlp_b0", "f32"), ("ln_w", "f32"), ("ln_b", "f32"),
    ("head_w1", "f32"), ("head_b1", "f32"), ("head_w2", "f32"), ("head_b2", "f32"),
]

DEFAULT_S_H = 1.0 / 64.0      # h in [-2, 2] with 127 levels -> resolution 0.0156


def _q_rows(w):
    w = np.asarray(w, np.float32)
    scale = np.abs(w).max(axis=1) / 127.0
    scale = np.where(scale > 0, scale, 1e-8).astype(np.float32)
    return np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8), scale


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def forward_int8(window, quant, meta):
    """Reference int8 forward, identical arithmetic to the C# runner."""
    window = np.asarray(window, np.float32)
    H = quant["H"]
    T = len(window) - 1
    s_h = quant["s_h"]

    d = window[1:] - window[:-1]
    r = window[1:] - window[1:].mean(0)
    x = np.concatenate([d / quant["scale_d"], r / quant["scale_r"]], axis=1).astype(np.float32)

    def gru(sequence, direction):
        wih = quant[f"gru_wih_{direction}"]
        whh_q, whh_s = quant[f"gru_whh_{direction}_q"], quant[f"gru_whh_{direction}_s"]
        bih, bhh = quant[f"gru_bih_{direction}"], quant[f"gru_bhh_{direction}"]
        h = np.zeros(H, np.float32)
        hq = np.zeros(H, np.int32)
        out = np.zeros((T, H), np.float32)
        for t in range(T):
            gi = wih @ sequence[t] + bih
            gh = (whh_q.astype(np.int32) @ hq) * (s_h * whh_s) + bhh
            rr = _sigmoid(gi[:H] + gh[:H])
            zz = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
            nn = np.tanh(gi[2 * H:] + rr * gh[2 * H:])
            h = (1 - zz) * nn + zz * h
            hq = np.clip(np.rint(h / s_h), -127, 127).astype(np.int32)
            out[t] = h
        return out

    hidden = np.concatenate([gru(x, "f"), gru(x[::-1], "b")[::-1]], axis=1)
    energy = np.tanh(hidden @ quant["attn_w"].T + quant["attn_b"])
    energy = energy @ quant["attn_v"] + quant["attn_bv"]
    weight = np.exp(energy - energy.max())
    weight /= weight.sum()
    pooled = (hidden * weight[:, None]).sum(0)
    z = X._gelu(quant["mlp_w0"] @ pooled + quant["mlp_b0"])
    mu = z.mean()
    var = ((z - mu) ** 2).mean()
    z = (z - mu) / np.sqrt(var + 1e-5) * quant["ln_w"] + quant["ln_b"]
    g = X._gelu(quant["head_w1"] @ z + quant["head_b1"])
    logits = quant["head_w2"] @ g + quant["head_b2"]
    e = np.exp(logits - logits.max())
    return e / e.sum()


def build(model_dir: str, out_path: str, s_h: float = DEFAULT_S_H, delay_ms: float = 50.0,
          cooldown_ms: int = 300, model_thr: float = 0.50, peak_run: float = 250.0,
          peak_floor: float = 100.0):
    arrays, meta = X.load(os.path.join(model_dir, "tapnet_v12.npz"),
                          os.path.join(model_dir, "tapnet_v12.json"))
    cfg = meta["config"]
    quant = dict(H=cfg["h_gru"], HM=cfg["h_mlp"], HH=cfg["h_head"], s_h=np.float32(s_h),
                 scale_d=arrays["scale_d"], scale_r=arrays["scale_r"],
                 attn_w=arrays["attn_w"], attn_b=arrays["attn_b"],
                 attn_v=arrays["attn_v"], attn_bv=arrays["attn_bv"],
                 mlp_w0=arrays["mlp_w0"], mlp_b0=arrays["mlp_b0"],
                 ln_w=arrays["ln_w"], ln_b=arrays["ln_b"],
                 head_w1=arrays["head_w1"], head_b1=arrays["head_b1"],
                 head_w2=arrays["head_w2"], head_b2=arrays["head_b2"])
    for direction in ("f", "b"):
        quant[f"gru_wih_{direction}"] = arrays[f"gru_wih_{direction}"]
        q, s = _q_rows(arrays[f"gru_whh_{direction}"])
        quant[f"gru_whh_{direction}_q"], quant[f"gru_whh_{direction}_s"] = q, s
        quant[f"gru_bih_{direction}"] = arrays[f"gru_bih_{direction}"]
        quant[f"gru_bhh_{direction}"] = arrays[f"gru_bhh_{direction}"]

    cfg_f = np.array([14, D.FS, D.GRID_N - 1, delay_ms, cooldown_ms, model_thr,
                      len(meta["classes"]), peak_run, peak_floor, cfg["h_gru"], cfg["h_mlp"],
                      1, cfg["h_head"], cfg["attn"], D.PRE_MS, D.POST_MS, D.GRID_N, 1, 1,
                      int(meta.get("accept_from", 1))], np.float32)
    records = dict(quant)
    records["cfg"] = cfg_f
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as handle:
        for key, kind in INT8_LAYOUT:
            value = records[key]
            if kind == "i8":
                payload = np.ascontiguousarray(value, np.int8)
            else:
                payload = np.ascontiguousarray(value, np.float32)
            handle.write(struct.pack("<i", payload.size))
            handle.write(payload.tobytes())
    return dict(path=out_path, size=os.path.getsize(out_path), quant=quant, meta=meta, arrays=arrays)
