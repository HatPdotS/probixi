"""smooth_logits on CUDA: two separable passes over (frame, tile) programs.

Pass 1 correlates ``logits · m`` with the taps down the rows into a scratch
stack, pass 2 along the columns, then divides by ``den``; both reflect the
window at the border, repeatedly where a frame is narrower than the kernel.
Offsets are int64 and the frames go in launches of at most 2³¹ − 1 programs,
so every stack that fits in memory runs; nothing reads back to the host.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out

DEVICE = "cuda"

#: tile of one program: rows x columns
BH, BW = 8, 128
MAX_PROGRAMS = 2**31 - 1


def accepts(logits: Tensor, kernel: Tensor, mask: Optional[Tensor] = None, den: Optional[Tensor] = None) -> Accept:
    if logits.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{logits.dtype}: the kernel computes in float32 or float64")
    if not kernel.is_floating_point():
        return Accept.none("a kernel of a non-float dtype")
    if mask is not None:
        if mask.dtype != torch.bool:
            return Accept.none(f"a {mask.dtype} mask: the kernel takes a bool mask")
        if den is not None and not den.is_floating_point():
            return Accept.none("a denominator of a non-float dtype")
    used = [t for t in (logits, kernel, mask, den if mask is not None else None) if t is not None]
    if any(t.requires_grad for t in used):
        return Accept.none("an input needs gradients")
    if logits.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    if any(t.device != logits.device for t in used):
        return Accept.none("inputs on different devices")
    return Accept.all()


_kernels = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def reflect(i, n, period):
        # i reflected into 0..n-1 without repeating the edge, repeatedly;
        # period = max(2n - 2, 1), so n = 1 maps everything to 0
        j = i % period
        j = tl.where(j < 0, j + period, j)
        return tl.where(j < n, j, period - j)

    @triton.jit
    def vertical(
        X, M, A, T, H, W, PERIOD_H, TILES_W, TILES,
        P: tl.constexpr, MASKED: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    ):
        # T[b, r, c] = sum_d A[d] x[b, rr, c] m[rr, c], rr = reflect(r + d - P)
        pid = tl.program_id(0).to(tl.int64)
        b = pid // TILES
        t = pid % TILES
        rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
        cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
        inside = (rows < H) & (cols < W)
        frame = b * H * W
        acc = tl.zeros((BH, BW), dtype=T.dtype.element_ty)
        for d in tl.static_range(0, 2 * P + 1):
            rr = reflect(rows + (d - P), H, PERIOD_H)
            v = tl.load(X + frame + rr * W + cols, mask=inside, other=0.0)
            if MASKED:
                m = tl.load(M + rr * W + cols, mask=inside, other=0)
                v = v * m.to(v.dtype)
            acc += tl.load(A + d) * v
        tl.store(T + frame + rows * W + cols, acc, mask=inside)

    @triton.jit
    def horizontal(
        T, D, A, OUT, H, W, PERIOD_W, TILES_W, TILES,
        P: tl.constexpr, MASKED: tl.constexpr, F64: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    ):
        # OUT[b, r, c] = sum_d A[d] T[b, r, reflect(c + d - P)], over den[r, c] with a mask
        pid = tl.program_id(0).to(tl.int64)
        b = pid // TILES
        t = pid % TILES
        rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
        cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
        inside = (rows < H) & (cols < W)
        frame = b * H * W
        acc = tl.zeros((BH, BW), dtype=T.dtype.element_ty)
        for d in tl.static_range(0, 2 * P + 1):
            cc = reflect(cols + (d - P), W, PERIOD_W)
            acc += tl.load(A + d) * tl.load(T + frame + rows * W + cc, mask=inside, other=0.0)
        if MASKED:
            den = tl.load(D + rows * W + cols, mask=inside, other=1.0)
            if F64:
                acc = acc / den  # IEEE in float64
            else:
                acc = tl.div_rn(acc, den)
        tl.store(OUT + frame + rows * W + cols, acc, mask=inside)

    return triton.cdiv, vertical, horizontal


def run(logits: Tensor, kernel: Tensor, mask: Optional[Tensor] = None, den: Optional[Tensor] = None) -> Out:
    from .reference import check, taps

    global _kernels
    check(logits, kernel, mask, den)
    shape = logits.shape
    x = (logits.reshape(1, *shape) if logits.ndim == 2 else logits).contiguous()
    B, H, W = x.shape
    out = torch.empty((B, H, W), dtype=logits.dtype, device=logits.device)
    if out.numel() == 0:
        return Out(out.reshape(shape))
    if _kernels is None:
        _kernels = _build()
    cdiv, vertical, horizontal = _kernels
    a = taps(kernel, logits).contiguous()
    masked = mask is not None
    m = mask.contiguous() if masked else x  # unused without a mask
    d = den.to(logits.dtype).contiguous() if masked else x
    tmp = torch.empty_like(out)
    P = a.numel() // 2
    tiles_w = cdiv(W, BW)
    tiles = cdiv(H, BH) * tiles_w
    per_launch = max(1, MAX_PROGRAMS // tiles)  # frames per launch: the grid's x limit
    f64 = logits.dtype == torch.float64
    for f0 in range(0, B, per_launch):
        f1 = min(B, f0 + per_launch)
        grid = ((f1 - f0) * tiles,)
        vertical[grid](x[f0:f1], m, a, tmp[f0:f1], H, W, max(2 * H - 2, 1), tiles_w, tiles, P=P, MASKED=masked, BH=BH, BW=BW, num_warps=4)
        horizontal[grid](
            tmp[f0:f1], d, a, out[f0:f1], H, W, max(2 * W - 2, 1), tiles_w, tiles,
            P=P, MASKED=masked, F64=f64, BH=BH, BW=BW, num_warps=4,
        )
    return Out(out.reshape(shape))
