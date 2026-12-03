"""The Triton (CUDA) kernel of pair_cc: one program per (crystal, partner).

A program walks crystal ``i``'s run in blocks of ``BLOCK`` reflections and finds
each key in partner ``j``'s run by a binary search whose depth the program
computes from ``j``'s run length, so nothing is read on the host and no run is
too long. Groups are taken ``GROUPS`` at a time (one pass for up to 16 groups).
Sums are float64, as in the reference. Grids beyond ``MAX_GRID`` programs are
launched in parts.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params
from .reference import SPREAD

DEVICE = "cuda"

#: reflections per block of a program
BLOCK = 128
#: groups per pass over a crystal's run
GROUPS = 16
#: programs per launch
MAX_GRID = 1 << 30

_INTS = (torch.int32, torch.int64)
_FLOATS = (torch.float32, torch.float64)


def accepts(
    offsets: Tensor,
    keys_a: Tensor,
    vals_a: Tensor,
    groups_a: Tensor,
    keys_b: Tensor,
    vals_b: Tensor,
    partners: Tensor,
    params: Params,
) -> Accept:
    tensors = (offsets, keys_a, vals_a, groups_a, keys_b, vals_b, partners)
    if any(t.dtype not in _INTS for t in (offsets, keys_a, groups_a, keys_b, partners)):
        return Accept.none("offsets, keys, groups and partners must be int32 or int64")
    if vals_a.dtype not in _FLOATS or vals_b.dtype != vals_a.dtype:
        return Accept.none(f"{vals_a.dtype}, {vals_b.dtype}: the kernel takes float32 or float64 values of one dtype")
    if vals_a.requires_grad or vals_b.requires_grad:
        return Accept.none("the values need gradients")
    if any(t.device != keys_a.device for t in tensors) or keys_a.device.index != torch.cuda.current_device():
        return Accept.none("not all on the current CUDA device")
    return Accept.all()


@triton.jit
def correlate(
    OFF, KA, VA, GA, KB, VB, J, CC, NOVL,
    first, n_partners, n_groups,
    GP: tl.constexpr,
    B: tl.constexpr,
    SPREAD: tl.constexpr,
):
    pid = first + tl.program_id(0).to(tl.int64)
    i = pid // n_partners
    j = tl.load(J + pid).to(tl.int64)
    a0 = tl.load(OFF + i).to(tl.int64)
    na = tl.load(OFF + i + 1).to(tl.int64) - a0
    b0 = tl.load(OFF + j).to(tl.int64)
    nb = tl.load(OFF + j + 1).to(tl.int64) - b0
    # lower_bound over nb keys needs ceil(log2(nb + 1)) halvings; one spare
    # covers the rounding of log2, and a lane whose range is empty stays put
    steps = (tl.log2((nb + 1).to(tl.float32)) + 2.0).to(tl.int32)

    total_cc = tl.zeros((GP,), tl.float64)
    total_n = tl.zeros((GP,), tl.int32)
    for g0 in range(0, n_groups, GP):
        g_id = g0 + tl.arange(0, GP)
        g_live = g_id < n_groups
        sxy = tl.zeros((GP,), tl.float64)
        sx = tl.zeros((GP,), tl.float64)
        sy = tl.zeros((GP,), tl.float64)
        sx2 = tl.zeros((GP,), tl.float64)
        sy2 = tl.zeros((GP,), tl.float64)
        cnt = tl.zeros((GP,), tl.int32)
        for s in range(0, na, B):
            o = s + tl.arange(0, B).to(tl.int64)
            live = o < na
            key = tl.load(KA + a0 + o, live, 0)
            grp = tl.load(GA + a0 + o, live, -1)
            live = live & (grp >= g0) & (grp < g0 + GP) & (grp < n_groups)

            lo = tl.zeros((B,), tl.int64)
            hi = tl.zeros((B,), tl.int64) + nb
            for _ in range(steps):
                open_ = live & (lo < hi)
                mid = (lo + hi) // 2
                probe = tl.load(KB + b0 + mid, open_, 0)
                less = open_ & (probe < key)
                lo = tl.where(less, mid + 1, lo)
                hi = tl.where(open_ & (probe >= key), mid, hi)

            found = live & (lo < nb)
            found = found & (tl.load(KB + b0 + lo, found, 0) == key)
            av = tl.where(found, tl.load(VA + a0 + o, found, 0.0).to(tl.float64), 0.0)
            bv = tl.where(found, tl.load(VB + b0 + lo, found, 0.0).to(tl.float64), 0.0)
            sel = found[None, :] & (grp[None, :] == g_id[:, None])
            a = tl.where(sel, av[None, :], 0.0)
            b = tl.where(sel, bv[None, :], 0.0)
            sxy += tl.sum(a * b, 1)
            sx += tl.sum(a, 1)
            sy += tl.sum(b, 1)
            sx2 += tl.sum(a * a, 1)
            sy2 += tl.sum(b * b, 1)
            cnt += tl.sum(sel.to(tl.int32), 1)

        count = cnt.to(tl.float64)
        safe = tl.maximum(count, 1.0)
        t1 = sx2 - sx * sx / safe
        t2 = sy2 - sy * sy / safe
        spread = tl.full((GP,), SPREAD, tl.float64)
        good = g_live & (count >= 2.0) & (t1 > spread * sx2) & (t2 > spread * sy2)
        total_cc += tl.where(good, (sxy - sx * sy / safe) / lib.sqrt(tl.where(good, t1 * t2, 1.0)), 0.0)
        total_n += tl.where(g_live, cnt, 0)

    tl.store(CC + pid, (tl.sum(total_cc, 0) / n_groups).to(CC.dtype.element_ty))
    tl.store(NOVL + pid, tl.sum(total_n, 0))


def run(
    offsets: Tensor,
    keys_a: Tensor,
    vals_a: Tensor,
    groups_a: Tensor,
    keys_b: Tensor,
    vals_b: Tensor,
    partners: Tensor,
    params: Params,
) -> Out:
    n, n_partners = partners.shape
    n_groups = int(params.n_groups)
    device = keys_a.device
    total = n * n_partners
    novl = torch.zeros(total, dtype=torch.int32, device=device)
    cc = torch.zeros(total, dtype=vals_a.dtype, device=device)
    if total == 0 or n_groups <= 0:
        return Out(cc.view(n, n_partners), novl.view(n, n_partners))
    gp = min(GROUPS, max(2, triton.next_power_of_2(n_groups)))
    args = [t.contiguous() for t in (offsets, keys_a, vals_a, groups_a, keys_b, vals_b, partners.reshape(-1))]
    with torch.cuda.device(device):
        for first in range(0, total, MAX_GRID):
            grid = (min(MAX_GRID, total - first),)
            correlate[grid](
                *args, cc, novl, first, n_partners, n_groups,
                GP=gp, B=BLOCK, SPREAD=SPREAD, num_warps=4,
            )
    return Out(cc.view(n, n_partners), novl.view(n, n_partners))
