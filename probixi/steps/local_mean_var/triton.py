"""local_mean_var on CUDA: two separable passes (probixi/kernels/local_mean_var.py).

Frames go in chunks: at most ``WORK`` pixels of scratch per map (one frame at
least) and at most 2^31 - 1 programs per launch, so every stack that fits in
memory runs, on whichever CUDA device holds it. Nothing reads back to the host.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params, radii

DEVICE = "cuda"

#: tile of one program: rows x columns
BH, BW = 4, 128
MAX_PROGRAMS = 2**31 - 1
#: pixels per scratch map (four maps): frames are processed in chunks of this size
WORK = 2**24


def accepts(
    residual: Tensor,
    mask: Tensor,
    count: Optional[Tensor] = None,
    clip_hi: Optional[Tensor] = None,
    params: Params = Params(),
) -> Accept:
    if residual.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{residual.dtype}: the kernel computes in float32 or float64")
    if any(t is not None and t.requires_grad for t in (residual, mask, count, clip_hi)):
        return Accept.none("an input needs gradients")
    return Accept.all()


def run(
    residual: Tensor,
    mask: Tensor,
    count: Optional[Tensor] = None,
    clip_hi: Optional[Tensor] = None,
    params: Params = Params(),
) -> Out:
    from .reference import check

    check(residual, mask, count, clip_hi)
    shape, dtype = residual.shape, residual.dtype
    r3 = (residual.reshape(1, *shape) if residual.ndim == 2 else residual).contiguous()
    B, H, W = r3.shape
    mean = torch.empty((B, H, W), dtype=dtype, device=residual.device)
    var = torch.empty_like(mean)
    if mean.numel() == 0:
        return Out(mean.reshape(shape), var.reshape(shape))

    from triton import cdiv

    from ...kernels.local_mean_var import horizontal, vertical

    ro, ri = radii(params)
    R = max(ro, ri, 0)
    tiles_w = cdiv(W, BW)
    tiles = cdiv(H, BH) * tiles_w
    f64 = dtype == torch.float64
    opts = dict(BH=BH, BW=BW, num_warps=4, enable_fp_fusion=False)
    with torch.cuda.device(residual.device):
        m = mask.to(dtype).contiguous()
        if count is None:
            # the annulus' valid-pixel count, once for every frame
            so, si, n = (torch.empty((H, W), dtype=dtype, device=residual.device) for _ in range(3))
            vertical[(tiles,)](m, m, m, so, si, so, si, H, W, tiles_w, tiles, 0, ro, ri, R,
                               HAS_CLIP=False, MASK_ONLY=True, **opts)
            horizontal[(tiles,)](so, si, so, si, n, n, n, H, W, tiles_w, tiles, ro, ri, R,
                                 MASK_ONLY=True, F64=f64, **opts)
        else:
            n = count.to(dtype).contiguous()
        if clip_hi is None:
            clip, clip_stride = r3, 0
        else:
            clip = torch.broadcast_to(clip_hi.to(dtype), shape)
            if clip.ndim == 3 and clip.stride(0) != 0:
                clip, clip_stride = clip.contiguous(), H * W  # one clip map per frame
            else:
                clip, clip_stride = clip.reshape(-1, H, W)[0].contiguous(), 0  # one for all
        per = max(1, min(MAX_PROGRAMS // tiles, WORK // (H * W)))
        work = [torch.empty((min(per, B), H, W), dtype=dtype, device=residual.device) for _ in range(4)]
        for f0 in range(0, B, per):
            f1 = min(B, f0 + per)
            grid = ((f1 - f0) * tiles,)
            c = clip[f0:f1] if clip_stride else clip
            vertical[grid](r3[f0:f1], c, m, *work, H, W, tiles_w, tiles, clip_stride, ro, ri, R,
                           HAS_CLIP=clip_hi is not None, MASK_ONLY=False, **opts)
            horizontal[grid](*work, n, mean[f0:f1], var[f0:f1], H, W, tiles_w, tiles, ro, ri, R,
                             MASK_ONLY=False, F64=f64, **opts)
    return Out(mean.reshape(shape), var.reshape(shape))
