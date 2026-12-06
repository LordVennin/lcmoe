"""Simple CPU quantizers used only to study compressibility of quantized codes.

Each returns the packed code stream (uint8) and the number of code bits per weight.
Scales are tiny (<1% of the codes) and are not included in the stream.
"""
from __future__ import annotations

import numpy as np
import torch

# NF4 levels from bitsandbytes (quantiles of N(0,1), normalised to [-1, 1]).
NF4 = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
                0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                0.7229568362236023, 1.0], dtype=np.float32)


def _pack_nibbles(codes: np.ndarray) -> np.ndarray:
    codes = codes.reshape(-1, 2)
    return (codes[:, 0] << 4 | codes[:, 1]).astype(np.uint8)


def int8_rowwise(w: torch.Tensor) -> tuple[np.ndarray, int]:
    """Symmetric per-output-row absmax int8."""
    w = w.float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q.numpy().view(np.uint8).reshape(-1), 8


def int4_rowwise(w: torch.Tensor) -> tuple[np.ndarray, int]:
    """Symmetric per-output-row absmax, 15 uniform levels, two codes per byte."""
    w = w.float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7
    q = (torch.round(w / scale).clamp(-7, 7) + 8).to(torch.uint8)
    return _pack_nibbles(q.numpy().reshape(-1)), 4


def nf4_blockwise(w: torch.Tensor, block: int = 64) -> tuple[np.ndarray, int]:
    """bitsandbytes-style NF4: blocks of 64, absmax scale, nearest NF4 level."""
    x = w.float().numpy().reshape(-1, block)
    x = x / np.maximum(np.abs(x).max(axis=1, keepdims=True), 1e-12)
    mids = (NF4[1:] + NF4[:-1]) / 2
    codes = np.searchsorted(mids, x.reshape(-1)).astype(np.uint8)
    return _pack_nibbles(codes), 4


QUANTIZERS = {"int8": int8_rowwise, "int4": int4_rowwise, "nf4": nf4_blockwise}
