"""Triton kernels of the step select_seed_peaks (probixi/steps/select_seed_peaks).

The ``cap`` best of N peaks, best first, in the order of the reference: an
int64 key per peak, larger first, equal keys in index order. Three launches,
no host sync, every N (the host only reads shapes):

1. ``_keys``: each peak's key (``reference.ordered`` of the intensity, or
   ``reference.nearness`` of q), many programs.
2. ``_threshold``: one program finds the key K* and index I* of the
   ``cap``-th best peak. A radix select over the 64 key bits, 4 per pass (16
   passes over the keys, each counting the digits of the peaks that share the
   bits chosen so far), then one scan for the r-th peak of key K* in index
   order.
3. ``_rank``: a peak is chosen when its key beats K*, or equals it at an index
   up to I*. Each chosen peak counts the peaks that beat it, in chunks of
   ``RANK_J``: that count is its place in the output. Exactly ``cap`` peaks are
   chosen and their counts are 0 .. cap - 1, so every slot is written once.
   Programs without a chosen peak return at once: O(N) per program that holds
   one, O(cap N) in all.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib

KEYS_BLOCK = 1024
SCAN_BLOCK = 1024
RANK_I = 64
RANK_J = 256


@triton.jit
def _ordered(v, IS64: tl.constexpr):
    # reference.ordered: -0.0 as +0.0, the bits made monotonic, NaN above +inf
    v = tl.where(v == 0, 0.0, v)
    if IS64:
        b = v.to(tl.int64, bitcast=True)
        k = tl.where(b < 0, b ^ 0x7FFFFFFFFFFFFFFF, b)
    else:
        b32 = v.to(tl.int32, bitcast=True)
        k = tl.where(b32 < 0, b32 ^ 0x7FFFFFFF, b32).to(tl.int64)
    return tl.where(v != v, 0x7FFFFFFFFFFFFFFF, k)


@triton.jit(do_not_specialize=["N"])
def _keys(SRC, KEY, N, NEAREST: tl.constexpr, IS64: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    if NEAREST:
        x = tl.load(SRC + 3 * i, m, 0.0)
        y = tl.load(SRC + 3 * i + 1, m, 0.0)
        z = tl.load(SRC + 3 * i + 2, m, 0.0)
        # (x*x + y*y) + z*z, each operation rounded: never contracted to an fma
        s = lib.add_rn(lib.add_rn(lib.mul_rn(x, x), lib.mul_rn(y, y)), lib.mul_rn(z, z))
        k = -1 - _ordered(s, IS64)
    else:
        k = _ordered(tl.load(SRC + i, m, 0.0), IS64)
    tl.store(KEY + i, k, m)


@triton.jit(do_not_specialize=["N", "CAP"])
def _threshold(KEY, STATE, N, CAP, BLOCK: tl.constexpr):
    # STATE = [K*, I*]: the key and index of the CAP-th best peak (0 < CAP < N)
    digits = tl.arange(0, 16)
    prefix = tl.full((), 0, tl.int64)  # the key bits chosen so far
    high = tl.full((), 0, tl.int64)  # which bits those are
    r = tl.full((), 0, tl.int32) + CAP  # the r-th best among the peaks matching prefix
    for p in range(16):
        shift = (60 - 4 * p).to(tl.int64)
        flip = tl.where(p == 0, 8, 0).to(tl.int64)  # the sign bit orders the other way
        hist = tl.zeros((16,), tl.int32)
        for j0 in range(0, N, BLOCK):
            j = j0 + tl.arange(0, BLOCK)
            m = j < N
            k = tl.load(KEY + j, m, 0)
            m = m & ((k & high) == prefix)
            d = (((k >> shift) & 15) ^ flip).to(tl.int32)
            hist += tl.sum(((d[:, None] == digits[None, :]) & m[:, None]).to(tl.int32), axis=0)
        # above[d]: peaks with a larger digit; the chosen digit is where r falls
        above = tl.sum(tl.where(digits[None, :] > digits[:, None], hist[None, :], 0), axis=1)
        ok = (above < r) & (above + hist >= r)
        dsel = tl.max(tl.where(ok, digits, -1), axis=0)
        r = r - tl.sum(tl.where(digits == dsel, above, 0), axis=0)
        prefix = prefix | ((dsel.to(tl.int64) ^ flip) << shift)
        high = high | (tl.full((), 15, tl.int64) << shift)
    # I*: the r-th peak of key K* in index order
    carry = tl.full((), 0, tl.int32)
    found = tl.full((), -1, tl.int32)
    for j0 in range(0, N, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        m = j < N
        k = tl.load(KEY + j, m, 0)
        eq = (m & (k == prefix)).to(tl.int32)
        c = tl.cumsum(eq, axis=0) + carry
        found = tl.maximum(found, tl.max(tl.where((eq > 0) & (c == r), j, -1), axis=0))
        carry += tl.sum(eq, axis=0)
    tl.store(STATE, prefix)
    tl.store(STATE + 1, found.to(tl.int64))


@triton.jit(do_not_specialize=["N"])
def _rank(KEY, STATE, OUT, N, BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    i = tl.program_id(0) * BLOCK_I + tl.arange(0, BLOCK_I)
    mi = i < N
    ki = tl.load(KEY + i, mi, 0)
    kstar = tl.load(STATE)
    istar = tl.load(STATE + 1)
    chosen = mi & ((ki > kstar) | ((ki == kstar) & (i <= istar)))
    if tl.max(chosen.to(tl.int32), axis=0) > 0:
        # the peaks that beat a chosen peak are chosen too: its count is its slot
        count = tl.zeros((BLOCK_I,), tl.int32)
        for j0 in range(0, N, BLOCK_J):
            j = j0 + tl.arange(0, BLOCK_J)
            mj = j < N
            kj = tl.load(KEY + j, mj, 0)
            beats = (kj[None, :] > ki[:, None]) | ((kj[None, :] == ki[:, None]) & (j[None, :] < i[:, None]))
            count += tl.sum((beats & mj[None, :]).to(tl.int32), axis=1)
        tl.store(OUT + count, i.to(tl.int64), chosen)


def select(values: torch.Tensor, cap: int, nearest: bool) -> torch.Tensor:
    """The ``cap`` best rows of ``values`` (0 < cap < N), best first.

    ``values`` is contiguous float32 or float64 on the current CUDA device:
    intensities (N,), the brightest first, or q (N, 3), the lowest |q| first.
    """
    n = values.shape[0]
    device = values.device
    key = torch.empty(n, dtype=torch.int64, device=device)
    state = torch.empty(2, dtype=torch.int64, device=device)
    out = torch.empty(cap, dtype=torch.int64, device=device)
    is64 = values.dtype == torch.float64
    _keys[(triton.cdiv(n, KEYS_BLOCK),)](values, key, n, NEAREST=nearest, IS64=is64, BLOCK=KEYS_BLOCK)
    _threshold[(1,)](key, state, n, cap, BLOCK=SCAN_BLOCK, num_warps=8)
    _rank[(triton.cdiv(n, RANK_I),)](key, state, out, n, BLOCK_I=RANK_I, BLOCK_J=RANK_J, num_warps=8)
    return out
