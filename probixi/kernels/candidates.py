"""The candidate stage on CUDA (probixi/steps/rank, take, first_pass).

- ``rank``: a program per (frame, block of BLOCK_J candidates) counts, for each
  candidate, the candidates of its frame that come before it in the step's
  total order (eligible first, then by score with NaN highest, then by index),
  looping over the frame in blocks of BLOCK_I: that count is its rank, and the
  candidate is written there. The frame's rmsd maximum comes first, by the same
  loop. The score follows the reference operation by operation in the dtype
  of the inputs, with division rounded to nearest and no fused multiply-add, so
  the order is the reference's exactly.
- ``take``: one element of ``(F, count)`` per lane.
- ``first_pass``: BLOCK_F frames per program, looping over the columns in
  blocks of BLOCK_R.

Every size runs: int64 offsets, loops over chunks of candidates and columns,
and a grid of at most MAX_PROGRAMS programs that loop over the work. No host
sync.
"""

import numpy as np
import torch
import triton
import triton.language as tl

#: candidates compared at a time (i) and ranked per program (j)
BLOCK_I = 64
BLOCK_J = 64
#: elements of take's output per program
BLOCK = 1024
#: the most programs launched; more work is looped over
MAX_PROGRAMS = 1 << 16


@triton.jit
def _float(bits, F64: tl.constexpr):
    # a host float, passed as the signed integer of its bits
    if F64:
        x = bits.to(tl.int64).to(tl.float64, bitcast=True)
    else:
        x = bits.to(tl.int32).to(tl.float32, bitcast=True)
    return x


@triton.jit
def _score(SOFT, RMSD, VALID, offs, live, denom, F64: tl.constexpr):
    # soft - rmsd / denom where valid, else -inf; the validity mask too. Division
    # rounded to nearest: div_rn in float32 (``/`` is approximate there), ``/``
    # in float64 (div.rn.f64)
    s = tl.load(SOFT + offs, mask=live, other=0.0)
    r = tl.load(RMSD + offs, mask=live, other=0.0)
    v = tl.load(VALID + offs, mask=live, other=0) != 0
    d = tl.zeros_like(r) + denom
    if F64:
        q = r / d
    else:
        q = tl.div_rn(r, d)
    x = s - q
    return tl.where(v, x, float("-inf")), v


@triton.jit(do_not_specialize=["F", "K", "n_jb", "min_indexed", "floor_bits"])
def rank_kernel(
    SOFT,
    RMSD,
    NIDX,
    VALID,
    ORDER,
    NELIG,
    F,
    K,
    n_jb,
    min_indexed,
    floor_bits,
    F64: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    total = F.to(tl.int64) * n_jb
    n_jb64 = n_jb.to(tl.int64)
    K64 = K.to(tl.int64)
    for w in range(tl.program_id(0).to(tl.int64), total, tl.num_programs(0).to(tl.int64)):
        f = w // n_jb64
        jb = w - f * n_jb64
        base = f * K64

        # rmsd_max = max over the frame of where(valid, rmsd, 0), NaN if any is NaN,
        # then clamp_min(floor) keeping NaN
        acc = tl.full([BLOCK_I], float("-inf"), RMSD.dtype.element_ty)
        nan = tl.zeros([BLOCK_I], tl.int32)
        for i0 in range(0, K64, BLOCK_I):
            i = i0 + tl.arange(0, BLOCK_I)
            live = i < K64
            r = tl.load(RMSD + base + i, mask=live, other=0.0)
            v = tl.load(VALID + base + i, mask=live, other=0) != 0
            r = tl.where(v, r, 0.0)
            nan = nan | (r != r).to(tl.int32)
            acc = tl.where(live & (r > acc), r, acc)
        mx = tl.max(acc, 0)
        mx = tl.where(tl.max(nan, 0) > 0, float("nan"), mx)
        lo = _float(floor_bits, F64)
        mx = tl.where(mx < lo, lo, mx)
        denom = mx * 1000.0

        j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
        jlive = j < K64
        sj, vj = _score(SOFT, RMSD, VALID, base + j, jlive, denom, F64)
        nj = tl.load(NIDX + base + j, mask=jlive, other=0)
        ej = (vj & (nj >= min_indexed)).to(tl.int32)
        sj_nan = sj != sj
        sj_num = sj == sj
        cnt = tl.zeros([BLOCK_J], tl.int64)
        nel = tl.zeros([BLOCK_I], tl.int64)
        for i0 in range(0, K64, BLOCK_I):
            i = i0 + tl.arange(0, BLOCK_I)
            ilive = i < K64
            si, vi = _score(SOFT, RMSD, VALID, base + i, ilive, denom, F64)
            ni = tl.load(NIDX + base + i, mask=ilive, other=0)
            ei = (vi & (ni >= min_indexed) & ilive).to(tl.int32)
            nel += ei.to(tl.int64)
            si_nan = si != si
            # i before j: eligible before not; then the higher score (NaN highest);
            # then the lower index
            higher = (si[:, None] > sj[None, :]) | (si_nan[:, None] & sj_num[None, :])
            equal = (si[:, None] == sj[None, :]) | (si_nan[:, None] & sj_nan[None, :])
            ea = ei[:, None]
            eb = ej[None, :]
            before = (ea > eb) | ((ea == eb) & (higher | (equal & (i[:, None] < j[None, :]))))
            before = before & ilive[:, None]
            cnt += tl.sum(before.to(tl.int32), 0).to(tl.int64)
        tl.store(ORDER + base + cnt, j, mask=jlive)
        if jb == 0:
            tl.store(NELIG + f, tl.sum(nel, 0))


@triton.jit(do_not_specialize=["F", "K", "count", "start"])
def take_kernel(ORDER, NELIG, INDEX, REAL, F, K, count, start, BLOCK: tl.constexpr):
    e = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    count64 = count.to(tl.int64)
    K64 = K.to(tl.int64)
    live = e < F.to(tl.int64) * count64
    f = e // count64
    r = start.to(tl.int64) + (e - f * count64)
    col = tl.minimum(r, K64 - 1)
    idx = tl.load(ORDER + f * K64 + col, mask=live & (K64 > 0), other=0)
    n = tl.load(NELIG + f, mask=live, other=0)
    tl.store(INDEX + e, idx, mask=live)
    tl.store(REAL + e, (r < n).to(tl.uint8), mask=live)


@triton.jit(do_not_specialize=["F", "R"])
def first_pass_kernel(PASSED, COL, HIT, F, R, BLOCK_F: tl.constexpr, BLOCK_R: tl.constexpr):
    f = tl.program_id(0).to(tl.int64) * BLOCK_F + tl.arange(0, BLOCK_F)
    flive = f < F
    R64 = R.to(tl.int64)
    best = tl.zeros([BLOCK_F], tl.int64) + R64
    for r0 in range(0, R64, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        m = flive[:, None] & (r[None, :] < R64)
        p = tl.load(PASSED + f[:, None] * R64 + r[None, :], mask=m, other=0) != 0
        first = tl.min(tl.where(p, r[None, :], R64), 1)
        best = tl.minimum(best, first)
    hit = best < R64
    tl.store(COL + f, tl.where(hit, best, 0), mask=flive)
    tl.store(HIT + f, hit.to(tl.uint8), mask=flive)


def _bits(value: float, f64: bool) -> int:
    # value rounded to the dtype as torch casts a host scalar, as a signed integer
    if f64:
        return int(np.array(value, dtype=np.float64).view(np.int64))
    return int(np.array(value, dtype=np.float32).view(np.int32))


def rank(soft, rmsd, n_indexed, valid, min_indexed: int, floor: float):
    """(F, K) soft, rmsd (float32 or float64, one dtype), n_indexed (int32 or
    int64) and valid (bool) on one CUDA device -> order (F, K) int64,
    n_eligible (F,) int64."""
    F, K = soft.shape
    device = soft.device
    order = torch.empty((F, K), dtype=torch.int64, device=device)
    n_eligible = torch.zeros(F, dtype=torch.int64, device=device)
    if F == 0 or K == 0:
        return order, n_eligible
    f64 = soft.dtype == torch.float64
    n_jb = triton.cdiv(K, BLOCK_J)
    grid = (min(F * n_jb, MAX_PROGRAMS),)
    with torch.cuda.device(device):
        rank_kernel[grid](
            soft.contiguous(),
            rmsd.contiguous(),
            n_indexed.contiguous(),
            valid.contiguous().view(torch.uint8),
            order,
            n_eligible,
            F,
            K,
            n_jb,
            int(min_indexed),
            _bits(floor, f64),
            F64=f64,
            BLOCK_I=BLOCK_I,
            BLOCK_J=BLOCK_J,
            enable_fp_fusion=False,
        )
    return order, n_eligible


def take(order, n_eligible, start: int, count: int):
    """order (F, K) and n_eligible (F,) int64 on one CUDA device -> index
    (F, count) int64, real (F, count) bool."""
    F, K = order.shape
    device = order.device
    index = torch.empty((F, count), dtype=order.dtype, device=device)
    real = torch.empty((F, count), dtype=torch.uint8, device=device)
    n = F * count
    if n:
        with torch.cuda.device(device):
            take_kernel[(triton.cdiv(n, BLOCK),)](
                order.contiguous(), n_eligible.contiguous(), index, real, F, K, count, int(start), BLOCK=BLOCK
            )
    return index, real.view(torch.bool)


def first_pass(passed):
    """passed (F, R) bool on a CUDA device -> col (F,) int64, hit (F,) bool."""
    F, R = passed.shape
    device = passed.device
    col = torch.zeros(F, dtype=torch.int64, device=device)
    hit = torch.zeros(F, dtype=torch.uint8, device=device)
    if F:
        block_r = min(max(triton.next_power_of_2(R), 16), 256)
        block_f = max(4096 // block_r, 16)
        with torch.cuda.device(device):
            first_pass_kernel[(triton.cdiv(F, block_f),)](
                passed.contiguous().view(torch.uint8), col, hit, F, R, BLOCK_F=block_f, BLOCK_R=block_r
            )
    return col, hit.view(torch.bool)
