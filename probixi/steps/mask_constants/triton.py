"""mask_constants on CUDA: one Triton kernel correlates the mask with a small
weight kernel, zero-padded or reflected at the border, and clamps.

It runs once per output: the box annulus as a ±1 weight kernel (count), the
smoothing kernel reflected (smooth_den), and ``u²`` per bank kernel (mf_den).
Each program takes a tile of output pixels and loops over the taps at run
time, so kernels and radii of any size run with one compiled kernel per mask
dtype, output dtype and padding. Offsets are int64 and the tiles go in
launches of at most 2³¹ − 1 programs, so every mask that fits in memory runs;
nothing reads back to the host.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from .._dispatch import Accept
from . import COUNT_FLOOR, SMOOTH_FLOOR, Out, Params

DEVICE = "cuda"

#: tile of one program: rows x columns
BH, BW = 8, 64
MAX_PROGRAMS = 2**31 - 1


def accepts(
    mask: Tensor,
    smooth_kernel: Optional[Tensor],
    mf_kernels: Sequence[Tensor] = (),
    params: Params = Params(),
) -> Accept:
    if params.dtype not in ("float32", "float64"):
        return Accept.none(f"{params.dtype}: the kernel computes in float32 or float64")
    if mask.is_complex():
        return Accept.none(f"a {mask.dtype} mask")
    kernels = ([smooth_kernel] if smooth_kernel is not None else []) + list(mf_kernels)
    if any(k.is_complex() for k in kernels):
        return Accept.none("a complex kernel")
    if mask.requires_grad or any(k.requires_grad for k in kernels):
        return Accept.none("an input needs gradients")
    if mask.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    if any(k.device != mask.device for k in kernels):
        return Accept.none("inputs on different devices")
    return Accept.all()


_kernels = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def correlate(
        M, K, LO, OUT, H, W, KH, KW, PERIOD_H, PERIOD_W, T0, TILES_W,
        REFLECT: tl.constexpr, CLAMP: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    ):
        # OUT[r, c] = sum_ab K[a, b] m[r + a - KH//2, c + b - KW//2], taps in row-major
        # order; m is zero outside the frame, or reflected (period 2(n - 1)) with REFLECT
        pid = tl.program_id(0).to(tl.int64) + T0
        rows = (pid // TILES_W) * BH + tl.arange(0, BH)[:, None]
        cols = (pid % TILES_W) * BW + tl.arange(0, BW)[None, :]
        inside = (rows < H) & (cols < W)
        acc = tl.zeros((BH, BW), dtype=OUT.dtype.element_ty)
        ph = KH // 2
        pw = KW // 2
        for a in range(0, KH):
            rr = rows + (a - ph)
            if REFLECT:
                rr = rr % PERIOD_H
                rr = tl.where(rr < 0, rr + PERIOD_H, rr)
                rr = tl.where(rr >= H, PERIOD_H - rr, rr)
                ok_r = inside
            else:
                ok_r = inside & (rr >= 0) & (rr < H)
            for b in range(0, KW):
                cc = cols + (b - pw)
                if REFLECT:
                    cc = cc % PERIOD_W
                    cc = tl.where(cc < 0, cc + PERIOD_W, cc)
                    cc = tl.where(cc >= W, PERIOD_W - cc, cc)
                    ok = ok_r
                else:
                    ok = ok_r & (cc >= 0) & (cc < W)
                wt = tl.load(K + a * KW + b)
                m = tl.load(M + rr * W + cc, mask=ok, other=0)
                acc += wt * m.to(acc.dtype)
        if CLAMP:
            lo = tl.load(LO)
            acc = tl.where(acc < lo, lo, acc)  # clamp_min; NaN passes, as in torch
        tl.store(OUT + rows * W + cols, acc, mask=inside)

    return triton.cdiv, correlate


def _correlate(m: Tensor, w: Tensor, reflect: bool, floor: Optional[float], out: Tensor) -> Tensor:
    global _kernels
    if _kernels is None:
        _kernels = _build()
    cdiv, correlate = _kernels
    H, W = m.shape
    kh, kw = w.shape
    w = w.contiguous()
    # a device scalar in the output dtype: Triton passes a Python float as float32
    lo = torch.full((1,), floor, dtype=out.dtype, device=out.device) if floor is not None else w
    tiles_w = cdiv(W, BW)
    tiles = cdiv(H, BH) * tiles_w
    for t0 in range(0, tiles, MAX_PROGRAMS):
        grid = (min(MAX_PROGRAMS, tiles - t0),)
        correlate[grid](
            m, w, lo, out, H, W, kh, kw, max(2 * (H - 1), 1), max(2 * (W - 1), 1), t0, tiles_w,
            REFLECT=reflect, CLAMP=floor is not None, BH=BH, BW=BW, num_warps=4,
        )
    return out


def run(
    mask: Tensor,
    smooth_kernel: Optional[Tensor],
    mf_kernels: Sequence[Tensor] = (),
    params: Params = Params(),
) -> Out:
    from .reference import annulus_weights, check, mf_weights, out_dtype, smooth_weights

    check(mask, smooth_kernel, mf_kernels, params)
    dtype = out_dtype(params)
    H, W = mask.shape
    dev = mask.device
    m = mask.contiguous()
    empty = mask.numel() == 0

    def new():
        return torch.empty((H, W), dtype=dtype, device=dev)

    count = None
    if params.annulus is not None:
        count = new()
        if not empty:
            inner, outer = (int(r) for r in params.annulus)
            _correlate(m, annulus_weights(inner, outer, dtype, dev), False, COUNT_FLOOR, count)
    smooth = None
    if smooth_kernel is not None:
        smooth = new()
        if not empty:
            _correlate(m, smooth_weights(smooth_kernel, dtype), True, SMOOTH_FLOOR, smooth)
    mf_den = torch.empty((len(mf_kernels), H, W), dtype=dtype, device=dev)
    if not empty:
        for i, kernel in enumerate(mf_kernels):
            _correlate(m, mf_weights(kernel, dtype), False, None, mf_den[i])
    return Out(count, smooth, mf_den)
