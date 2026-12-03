"""The matched filter on CUDA: two separable passes over (frame, tile) programs.

Pass 1 correlates ``z·m`` with the taps down the rows into a scratch stack,
pass 2 along the columns, then divides by ``sqrt(max(den, 1e-12))`` and the
scale. Offsets are int64 and the frames go in launches of at most 2³¹ − 1
programs, so every stack that fits in memory runs; nothing reads back to the
host.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params

DEVICE = "cuda"

#: tile of one program: rows x columns
BH, BW = 4, 128
MAX_PROGRAMS = 2**31 - 1


def accepts(z: Tensor, kernel: Tensor, mask: Tensor, den: Tensor, params: Params = Params()) -> Accept:
    if z.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{z.dtype}: the kernel computes in float32 or float64")
    if mask.dtype != torch.bool:
        return Accept.none(f"a {mask.dtype} mask: the kernel takes a bool mask")
    if not (kernel.is_floating_point() and den.is_floating_point()):
        return Accept.none("kernel or denominator of a non-float dtype")
    if z.requires_grad or kernel.requires_grad or den.requires_grad:
        return Accept.none("an input needs gradients")
    if z.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    if any(t.device != z.device for t in (kernel, mask, den)):
        return Accept.none("inputs on different devices")
    return Accept.all()


_kernels = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def vertical(Z, M, A, T, H, W, TILES_W, TILES, R: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
        # T[b, r, c] = sum_d A[d] z[b, r + d - R, c] m[r + d - R, c], zero outside the frame
        pid = tl.program_id(0).to(tl.int64)
        b = pid // TILES
        t = pid % TILES
        rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
        cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
        inside = (rows < H) & (cols < W)
        frame = b * H * W
        acc = tl.zeros((BH, BW), dtype=T.dtype.element_ty)
        for d in tl.static_range(0, 2 * R + 1):
            rr = rows + (d - R)
            ok = inside & (rr >= 0) & (rr < H)
            v = tl.load(Z + frame + rr * W + cols, mask=ok, other=0.0)
            m = tl.load(M + rr * W + cols, mask=ok, other=0)
            acc += tl.load(A + d) * (v * m.to(v.dtype))
        tl.store(T + frame + rows * W + cols, acc, mask=inside)

    @triton.jit
    def horizontal(
        T, D, A, S, OUT, H, W, TILES_W, TILES,
        R: tl.constexpr, SCALE: tl.constexpr, F64: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    ):
        # OUT = sum_d A[d] T[b, r, c + d - R] / sqrt(max(den, 1e-12)) / scale
        pid = tl.program_id(0).to(tl.int64)
        b = pid // TILES
        t = pid % TILES
        rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
        cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
        inside = (rows < H) & (cols < W)
        frame = b * H * W
        acc = tl.zeros((BH, BW), dtype=T.dtype.element_ty)
        for d in tl.static_range(0, 2 * R + 1):
            cc = cols + (d - R)
            ok = inside & (cc >= 0) & (cc < W)
            acc += tl.load(A + d) * tl.load(T + frame + rows * W + cc, mask=ok, other=0.0)
        den = tl.load(D + rows * W + cols, mask=inside, other=1.0)
        den = tl.where(den < 1e-12, 1e-12, den)  # clamp_min, NaN passes as in torch
        if F64:
            res = acc / tl.sqrt(den)  # IEEE in float64
            if SCALE:
                res = res / tl.load(S)
        else:
            res = tl.div_rn(acc, tl.sqrt_rn(den))
            if SCALE:
                res = tl.div_rn(res, tl.load(S))
        tl.store(OUT + frame + rows * W + cols, res, mask=inside)

    return triton.cdiv, vertical, horizontal


def run(z: Tensor, kernel: Tensor, mask: Tensor, den: Tensor, params: Params = Params()) -> Out:
    from .reference import check, taps

    global _kernels
    check(z, kernel, mask, den)
    shape = z.shape
    z3 = (z.reshape(1, *shape) if z.ndim == 2 else z).contiguous()
    B, H, W = z3.shape
    out = torch.empty((B, H, W), dtype=z.dtype, device=z.device)
    if out.numel() == 0:
        return Out(out.reshape(shape))
    if _kernels is None:
        _kernels = _build()
    cdiv, vertical, horizontal = _kernels
    a = taps(kernel, z).contiguous()
    m = mask.contiguous()
    d = den.to(z.dtype).contiguous()
    scaled = params.scale != 1.0
    # a device scalar: Triton passes a Python float as float32, and a host copy would sync
    s = torch.full((1,), params.scale, dtype=z.dtype, device=z.device) if scaled else a
    tmp = torch.empty_like(out)
    R = a.numel() // 2
    tiles_w = cdiv(W, BW)
    tiles = cdiv(H, BH) * tiles_w
    per_launch = max(1, MAX_PROGRAMS // tiles)  # frames per launch: the grid's x limit
    f64 = z.dtype == torch.float64
    for f0 in range(0, B, per_launch):
        f1 = min(B, f0 + per_launch)
        grid = ((f1 - f0) * tiles,)
        vertical[grid](z3[f0:f1], m, a, tmp[f0:f1], H, W, tiles_w, tiles, R=R, BH=BH, BW=BW, num_warps=4)
        horizontal[grid](
            tmp[f0:f1], d, a, s, out[f0:f1], H, W, tiles_w, tiles,
            R=R, SCALE=scaled, F64=f64, BH=BH, BW=BW, num_warps=4,
        )
    return Out(out.reshape(shape))
