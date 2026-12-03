"""clean_frames on CUDA: one elementwise pass over every pixel of every frame.

Launches are split so no grid exceeds 2^31 - 1 programs; offsets are int64.
Nothing is read back to the host.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params, check, compare_dtype

DEVICE = "cuda"
BLOCK = 1024
MAX_PROGRAMS = 2**31 - 1
_INPUTS = (torch.int8, torch.uint8, torch.int16, torch.uint16, torch.int32, torch.uint32,
           torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64)


def accepts(frames, below, above, equal, fill, params: Params = Params()) -> Accept:
    if frames.dtype not in _INPUTS:
        return Accept.none(f"{frames.dtype}: not a real or integer dtype the kernel loads")
    if params.dtype not in ("float32", "float64"):
        return Accept.none(f"output dtype {params.dtype}")
    if frames.requires_grad:
        return Accept.none("the frames need gradients")
    return Accept.all()


@triton.jit
def _clean(X, BELOW, ABOVE, EQUAL, FILL, OUT, OK, P, TOTAL, E, BASE,
           HAS_FILL: tl.constexpr, CMP64: tl.constexpr, OUT64: tl.constexpr, BLOCK: tl.constexpr):
    i = BASE + tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < TOTAL
    pix = i % P
    raw = tl.load(X + i, mask=m, other=0)
    if CMP64:
        v = raw.to(tl.float64)
    else:
        v = raw.to(tl.float32)
    lo = tl.load(BELOW + pix, mask=m, other=0.0)
    hi = tl.load(ABOVE + pix, mask=m, other=0.0)
    ok = ((v - v) == 0) & (v >= lo) & (v <= hi)  # finite: inf - inf and NaN are NaN
    for e in range(E):
        ok = ok & (v != tl.load(EQUAL + e * P + pix, mask=m, other=0.0))
    if OUT64:
        out = raw.to(tl.float64)
    else:
        out = raw.to(tl.float32)
    if HAS_FILL:
        out = tl.where(ok, out, tl.load(FILL + pix, mask=m, other=0.0))
    tl.store(OUT + i, out, mask=m)
    tl.store(OK + i, ok.to(tl.int8), mask=m)


def run(frames: Tensor, below: Tensor, above: Tensor, equal: Tensor, fill: Optional[Tensor],
        params: Params = Params()) -> Out:
    check(frames, below, above, equal, fill)
    B, H, W = frames.shape
    P = H * W
    dtype = getattr(torch, params.dtype)
    cd = compare_dtype(frames)
    dev = frames.device
    out = torch.empty((B, H, W), dtype=dtype, device=dev)
    ok = torch.empty((B, H, W), dtype=torch.bool, device=dev)
    total = B * P
    if total == 0:
        return Out(out, ok)
    with torch.cuda.device(dev):
        x = frames.contiguous()
        lo, hi = below.to(cd).contiguous(), above.to(cd).contiguous()
        eq = equal.to(cd).contiguous()
        fl = fill.to(dtype).contiguous() if fill is not None else lo  # unread without a fill
        step = MAX_PROGRAMS * BLOCK
        for base in range(0, total, step):
            n = min(step, total - base)
            _clean[(triton.cdiv(n, BLOCK),)](
                x, lo, hi, eq, fl, out, ok.view(torch.int8), P, total, eq.shape[0], base,
                HAS_FILL=fill is not None, CMP64=cd == torch.float64, OUT64=dtype == torch.float64,
                BLOCK=BLOCK, num_warps=4,
            )
    return Out(out, ok)
