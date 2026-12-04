"""seed on CUDA: the reference's two passes over every (direction or candidate,
peak) pair as kernels, the rest shared with it (reference.drive).

``_fitness``: one program per frame and block of directions, a loop over the
frame's peaks. ``_scores``: one program per frame and block of candidates, each
holding its A and A^-1, a loop over the frame's peaks. Both keep the reference's
float32 products in its order (launched with ``enable_fp_fusion=False``; the
cosine and the rounding are libdevice's, as torch's) and sum in float64, so the
inlier weights equal the reference's exactly and the fitness to its last bits.
Nothing is read back to the host.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib
from torch import Tensor

from .._dispatch import Accept
from .._ragged import Ragged
from . import Out, Params
from .reference import TWO_PI, drive

DEVICE = "cuda"
BLOCK_D = 128
BLOCK_C = 128


def accepts(q, weights, B_target, params: Params = Params()) -> Accept:
    if q.values.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{q.values.dtype}: q must be real")
    return Accept.all()


@triton.jit
def _fitness(LA, QP, W, TOTAL, SIZES, OUT, D, NMAX, two_pi, BLOCK_D: tl.constexpr):
    f = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    m = d < D
    l0 = tl.load(LA + d * 3, mask=m, other=0.0)
    l1 = tl.load(LA + d * 3 + 1, mask=m, other=0.0)
    l2 = tl.load(LA + d * 3 + 2, mask=m, other=0.0)
    n_f = tl.load(SIZES + f)
    acc = tl.zeros([BLOCK_D], dtype=tl.float64)
    for n in range(0, n_f):
        p = f * NMAX + n
        q0 = tl.load(QP + p * 3)
        q1 = tl.load(QP + p * 3 + 1)
        q2 = tl.load(QP + p * 3 + 2)
        wn = tl.load(W + p)
        proj = (l0 * q0 + l1 * q1) + l2 * q2
        acc += (lib.cos(two_pi * proj) * wn).to(tl.float64)
    tot = tl.load(TOTAL + f).to(tl.float64)
    tl.store(OUT + f.to(tl.int64) * D + d, acc / tot, mask=m)


@triton.jit
def _scores(A, AI, QP, W, SIZES, OUT, C, NMAX, tol2, BLOCK_C: tl.constexpr):
    f = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c < C
    base = (f.to(tl.int64) * C + c) * 9
    a00 = tl.load(A + base, mask=m, other=0.0)
    a01 = tl.load(A + base + 1, mask=m, other=0.0)
    a02 = tl.load(A + base + 2, mask=m, other=0.0)
    a10 = tl.load(A + base + 3, mask=m, other=0.0)
    a11 = tl.load(A + base + 4, mask=m, other=0.0)
    a12 = tl.load(A + base + 5, mask=m, other=0.0)
    a20 = tl.load(A + base + 6, mask=m, other=0.0)
    a21 = tl.load(A + base + 7, mask=m, other=0.0)
    a22 = tl.load(A + base + 8, mask=m, other=0.0)
    i00 = tl.load(AI + base, mask=m, other=0.0)
    i01 = tl.load(AI + base + 1, mask=m, other=0.0)
    i02 = tl.load(AI + base + 2, mask=m, other=0.0)
    i10 = tl.load(AI + base + 3, mask=m, other=0.0)
    i11 = tl.load(AI + base + 4, mask=m, other=0.0)
    i12 = tl.load(AI + base + 5, mask=m, other=0.0)
    i20 = tl.load(AI + base + 6, mask=m, other=0.0)
    i21 = tl.load(AI + base + 7, mask=m, other=0.0)
    i22 = tl.load(AI + base + 8, mask=m, other=0.0)
    n_f = tl.load(SIZES + f)
    acc = tl.zeros([BLOCK_C], dtype=tl.float64)
    for n in range(0, n_f):
        p = f * NMAX + n
        q0 = tl.load(QP + p * 3)
        q1 = tl.load(QP + p * 3 + 1)
        q2 = tl.load(QP + p * 3 + 2)
        wn = tl.load(W + p)
        h0 = lib.rint((i00 * q0 + i01 * q1) + i02 * q2)
        h1 = lib.rint((i10 * q0 + i11 * q1) + i12 * q2)
        h2 = lib.rint((i20 * q0 + i21 * q1) + i22 * q2)
        d0 = ((a00 * h0 + a01 * h1) + a02 * h2) - q0
        d1 = ((a10 * h0 + a11 * h1) + a12 * h2) - q1
        d2 = ((a20 * h0 + a21 * h1) + a22 * h2) - q2
        sq = (d0 * d0 + d1 * d1) + d2 * d2
        acc += tl.where(sq < tol2, wn, 0.0).to(tl.float64)
    tl.store(OUT + f.to(tl.int64) * C + c, acc, mask=m)


def _f32(x: float) -> float:
    # a host float as the float32 torch casts it to against a float32 tensor
    return float(torch.tensor(x, dtype=torch.float32))


def fitness(La: Tensor, qp: Tensor, w: Tensor, total: Tensor, sizes: Tensor) -> Tensor:
    F, N = qp.shape[0], qp.shape[1]
    D = La.shape[0]
    out = torch.empty((F, D), dtype=torch.float64, device=qp.device)
    _fitness[(F, triton.cdiv(D, BLOCK_D))](
        La.contiguous(), qp.contiguous(), w.contiguous(), total.contiguous(), sizes.to(torch.int32),
        out, D, N, _f32(TWO_PI), BLOCK_D=BLOCK_D, num_warps=4, enable_fp_fusion=False,
    )
    return out


def scores(A: Tensor, A_inv: Tensor, qp: Tensor, w: Tensor, sizes: Tensor, q_tolerance: float) -> Tensor:
    F, C, N = A.shape[0], A.shape[1], qp.shape[1]
    out = torch.empty((F, C), dtype=torch.float64, device=qp.device)
    _scores[(F, triton.cdiv(C, BLOCK_C))](
        A.contiguous(), A_inv.contiguous(), qp.contiguous(), w.contiguous(), sizes.to(torch.int32),
        out, C, N, _f32(q_tolerance**2), BLOCK_C=BLOCK_C, num_warps=4, enable_fp_fusion=False,
    )
    return out


def run(q: Ragged, weights: Optional[Ragged], B_target: Tensor, params: Params = Params()) -> Out:
    with torch.cuda.device(q.values.device):
        return drive(q, weights, B_target, params, fitness, scores)
