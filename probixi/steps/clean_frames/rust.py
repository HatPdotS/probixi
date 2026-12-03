from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params, check, compare_dtype

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("clean_frames_f32")


def accepts(frames, below, above, equal, fill, params: Params = Params()) -> Accept:
    if frames.dtype.is_complex or frames.dtype == torch.bool:
        return Accept.none(f"{frames.dtype}: not a real or integer dtype")
    if params.dtype not in ("float32", "float64"):
        return Accept.none(f"output dtype {params.dtype}")
    if frames.requires_grad:
        return Accept.none("the frames need gradients")
    return Accept.all()


def run(frames: Tensor, below: Tensor, above: Tensor, equal: Tensor, fill: Optional[Tensor],
        params: Params = Params()) -> Out:
    import probixi_native

    check(frames, below, above, equal, fill)
    B, H, W = frames.shape
    cd = compare_dtype(frames)
    dtype = getattr(torch, params.dtype)
    # the values in the compare dtype (exact for every integer the frames hold)
    v = frames.to(cd).contiguous().reshape(B, H * W).numpy()
    lo = below.to(cd).contiguous().reshape(-1).numpy()
    hi = above.to(cd).contiguous().reshape(-1).numpy()
    eq = equal.to(cd).contiguous().reshape(equal.shape[0], H * W).numpy()
    fl = None if fill is None else fill.to(cd).contiguous().reshape(-1).numpy()
    fn = probixi_native.clean_frames_f64 if cd == torch.float64 else probixi_native.clean_frames_f32
    out, ok = fn(v, lo, hi, eq, fl, threads())
    out = torch.from_numpy(np.asarray(out)).reshape(B, H, W).to(dtype)
    return Out(out, torch.from_numpy(np.asarray(ok)).reshape(B, H, W))
