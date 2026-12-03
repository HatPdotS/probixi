"""Triton kernels of the local_mean_var step (probixi/steps/local_mean_var).

Two separable passes over (frame, tile) programs, as the reference's two 1-D
ones-convolutions:

1. ``vertical``: per pixel, the sums down the rows of ``r m`` and ``r^2 m``
   over the outer and the inner box (``r = min(residual, clip)``, computed on
   the fly), into four scratch maps;
2. ``horizontal``: the sums of those along the columns, then
   ``mean = (So - Si) / count``, ``var = max((S2o - S2i) / count - mean^2, 0)``.

With ``MASK_ONLY`` the same two passes sum the mask alone and write
``max(So - Si, 1)``: the count when none is given.

Terms are added in the reference's order (offset -R to R), without fused
multiply-adds (launched with ``enable_fp_fusion=False``) and with IEEE
division, so float32 results round as the reference's do. Offsets are int64.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def vertical(
    RES, CLIP, MASK, SO, SI, S2O, S2I,
    H, W, TILES_W, TILES, CLIP_STRIDE, RO, RI, R,
    HAS_CLIP: tl.constexpr, MASK_ONLY: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // TILES
    t = pid % TILES
    rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
    cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
    inside = (rows < H) & (cols < W)
    frame = b * H * W
    so = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    si = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    s2o = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    s2i = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    for d in range(-R, R + 1):
        rr = rows + d
        ok = inside & (rr >= 0) & (rr < H)
        m = tl.load(MASK + rr * W + cols, mask=ok, other=0.0)
        in_o = (d >= -RO) & (d <= RO)
        in_i = (d >= -RI) & (d <= RI)
        if MASK_ONLY:
            so += tl.where(in_o, m, 0.0)
            si += tl.where(in_i, m, 0.0)
        else:
            x = tl.load(RES + frame + rr * W + cols, mask=ok, other=0.0)
            if HAS_CLIP:
                c = tl.load(CLIP + b * CLIP_STRIDE + rr * W + cols, mask=ok, other=0.0)
                x = tl.where(x > c, c, x)  # torch.minimum: NaN in either gives NaN
                x = tl.where(c != c, c, x)
            rm = x * m
            rm2 = x * rm
            so += tl.where(in_o, rm, 0.0)
            si += tl.where(in_i, rm, 0.0)
            s2o += tl.where(in_o, rm2, 0.0)
            s2i += tl.where(in_i, rm2, 0.0)
    at = frame + rows * W + cols
    tl.store(SO + at, so, mask=inside)
    tl.store(SI + at, si, mask=inside)
    if not MASK_ONLY:
        tl.store(S2O + at, s2o, mask=inside)
        tl.store(S2I + at, s2i, mask=inside)


@triton.jit
def horizontal(
    SO, SI, S2O, S2I, COUNT, MEAN, VAR,
    H, W, TILES_W, TILES, RO, RI, R,
    MASK_ONLY: tl.constexpr, F64: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // TILES
    t = pid % TILES
    rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
    cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
    inside = (rows < H) & (cols < W)
    frame = b * H * W
    so = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    si = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    s2o = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    s2i = tl.zeros((BH, BW), dtype=SO.dtype.element_ty)
    for d in range(-R, R + 1):
        cc = cols + d
        ok = inside & (cc >= 0) & (cc < W)
        ok_o = ok & (d >= -RO) & (d <= RO)
        ok_i = ok & (d >= -RI) & (d <= RI)
        at = frame + rows * W + cc
        so += tl.load(SO + at, mask=ok_o, other=0.0)
        si += tl.load(SI + at, mask=ok_i, other=0.0)
        if not MASK_ONLY:
            s2o += tl.load(S2O + at, mask=ok_o, other=0.0)
            s2i += tl.load(S2I + at, mask=ok_i, other=0.0)
    at = frame + rows * W + cols
    if MASK_ONLY:
        n = so - si
        tl.store(MEAN + at, tl.where(n < 1.0, 1.0, n), mask=inside)  # clamp_min(1)
    else:
        n = tl.load(COUNT + rows * W + cols, mask=inside, other=1.0)
        if F64:
            mean = (so - si) / n  # IEEE in float64
            ex2 = (s2o - s2i) / n
        else:
            mean = tl.div_rn(so - si, n)
            ex2 = tl.div_rn(s2o - s2i, n)
        var = ex2 - mean * mean
        tl.store(MEAN + at, mean, mask=inside)
        tl.store(VAR + at, tl.where(var < 0.0, 0.0, var), mask=inside)  # clamp_min(0); NaN passes
