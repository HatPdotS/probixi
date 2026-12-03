from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params, check, params_of

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("frame_background_f32")


def accepts(x, s, read, gain, bins, n_bins, cap, good, ring_info, weight, reference_profile, valid_mask,
            constants: Params = Params()) -> Accept:
    if x.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{x.dtype}: the kernel computes in float32 or float64")
    tensors = (x, s, read, cap, ring_info, weight, reference_profile)
    if any(t.requires_grad for t in tensors):
        return Accept.none("an input needs gradients")
    return Accept.all()


def run(x: Tensor, s: Tensor, read: Tensor, gain: float, bins: Tensor, n_bins: int, cap: Tensor,
        good: Tensor, ring_info: Tensor, weight: Tensor, reference_profile: Tensor, valid_mask: Tensor,
        constants: Params = Params()) -> Out:
    import probixi_native

    check(x, s, read, gain, bins, n_bins, cap, good, ring_info, weight, reference_profile, valid_mask)
    p = params_of(constants)
    dtype = x.dtype
    H, W = valid_mask.shape
    fn = probixi_native.frame_background_f32 if dtype == torch.float32 else probixi_native.frame_background_f64

    def arr(t: Tensor):
        return t.to(dtype).contiguous().numpy()

    mean, var, profile, level, sigma = fn(
        x.contiguous().numpy(),
        arr(s),
        arr(read),
        arr(cap),
        arr(weight),
        bins.to(torch.int64).contiguous().numpy(),
        valid_mask.reshape(-1).to(torch.uint8).contiguous().numpy(),
        good.to(torch.uint8).contiguous().numpy(),
        arr(ring_info),
        arr(reference_profile),
        float(gain),
        int(n_bins),
        int(H),
        int(W),
        int(p.frame_steps),
        float(p.huber_k),
        float(p.clip_k),
        int(p.local_inner),
        int(p.local_outer),
        threads(),
    )
    return Out(*(torch.from_numpy(a) for a in (mean, var, profile, level, sigma)))
