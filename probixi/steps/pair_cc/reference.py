"""The torch reference of pair_cc: every (reflection, partner) at once, no sync.

Each reflection ``r`` of crystal ``i`` is looked up, for each partner ``j`` of
``i``, in ``j``'s run of ``keys_b`` (the first row with an equal key). Runs are
sorted, so one ``searchsorted`` over all rows finds every lookup: a row of
``keys_b`` gets the composite key ``(crystal, rank of its key)``, which is
ascending over the whole array, and a lookup asks for ``(j, rank of keys_a[r])``.

Sums are accumulated per (pair, group) in float64 (float32 on MPS, which has no
float64), so the result does not depend on the order of the additions. The
(reflection, partner) grid is ``len(keys_a) x C`` whatever the run lengths; it
is walked in chunks of at most ``BUDGET`` elements, a block of partner columns at
a time, and every chunk size comes from shapes, never from the data.
"""

from __future__ import annotations

import torch
from torch import Tensor

from . import Out, Params

#: (reflection, partner) elements per chunk: about 100 bytes of temporaries each
BUDGET = 1 << 20
#: (pair, group) accumulators per block of partner columns, 48 bytes each
ACCUMULATORS = 1 << 20
#: a side whose sum of squared deviations is at most this fraction of its sum of
#: squares has no spread (rounding of the float64 sums is far below it)
SPREAD = 1e-12


def _cc(sums: Tensor, n_groups: int) -> tuple[Tensor, Tensor]:
    # sums (..., G, 6) of xy, x, y, x^2, y^2, count -> mean CC over the G groups, shared count
    sxy, sx, sy, sx2, sy2, count = sums.unbind(-1)
    safe = count.clamp(min=1.0)
    t1 = sx2 - sx * sx / safe
    t2 = sy2 - sy * sy / safe
    good = (count >= 2.0) & (t1 > SPREAD * sx2) & (t2 > SPREAD * sy2)
    cc = torch.where(good, (sxy - sx * sy / safe) / (t1 * t2).sqrt(), 0.0)
    return cc.sum(-1) / n_groups, count.sum(-1)


def pair_cc(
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
    cc = torch.zeros((n, n_partners), dtype=vals_a.dtype, device=device)
    novl = torch.zeros((n, n_partners), dtype=torch.int32, device=device)
    n_a, n_b = keys_a.shape[0], keys_b.shape[0]
    if n == 0 or n_partners == 0 or n_a == 0 or n_b == 0 or n_groups <= 0:
        return Out(cc, novl)
    acc = torch.float32 if device.type == "mps" else torch.float64

    off = offsets.to(torch.int64)
    ends = off[1:].contiguous()
    first, last = off[0], off[-1]
    ka, kb = keys_a.to(torch.int64), keys_b.to(torch.int64)

    # composite key of every row of keys_b, ascending: (crystal, rank of the key);
    # rows before the first run sort first, rows after the last sort last
    sorted_b = torch.sort(kb).values
    stride = n_b + 1
    rows_b = torch.arange(n_b, device=device)
    owner_b = torch.searchsorted(ends, rows_b, right=True)
    composite = owner_b * stride + torch.searchsorted(sorted_b, kb)
    composite = torch.where(rows_b < first, -1, torch.where(rows_b >= last, n * stride, composite))

    # each reflection of keys_a: its crystal, the rank of its key, whether it counts
    rows_a = torch.arange(n_a, device=device)
    owner_a = torch.searchsorted(ends, rows_a, right=True).clamp_(max=n - 1)
    rank_a = torch.searchsorted(sorted_b, ka)
    group = groups_a.to(torch.int64)
    counts = (rows_a >= first) & (rows_a < last) & (group >= 0) & (group < n_groups)
    group = group.clamp(0, n_groups - 1)
    x_all = vals_a.to(acc)

    width = max(1, min(n_partners, BUDGET // n_a, ACCUMULATORS // (n * n_groups)))
    height = max(1, BUDGET // width)
    for c0 in range(0, n_partners, width):
        c1 = min(c0 + width, n_partners)
        cols = c1 - c0
        sums = torch.zeros((n * cols * n_groups, 6), dtype=acc, device=device)
        column = torch.arange(cols, device=device)
        for r0 in range(0, n_a, height):
            r1 = min(r0 + height, n_a)
            i = owner_a[r0:r1, None]
            j = partners[owner_a[r0:r1], c0:c1].to(torch.int64)  # (rows, cols)
            at = torch.searchsorted(composite, j * stride + rank_a[r0:r1, None])
            hit = (at < off[j + 1]) & counts[r0:r1, None]
            at = at.clamp_(max=n_b - 1)
            hit &= kb[at] == ka[r0:r1, None]
            x = x_all[r0:r1, None].expand_as(at)
            y = vals_b[at].to(acc)
            terms = torch.stack([x * y, x, y, x * x, y * y, torch.ones_like(x)], dim=-1)
            terms = torch.where(hit[..., None], terms, 0.0)
            slot = ((i * cols + column) * n_groups + group[r0:r1, None]).reshape(-1)
            sums.index_add_(0, slot, terms.reshape(-1, 6))
        block_cc, block_n = _cc(sums.view(n, cols, n_groups, 6), n_groups)
        cc[:, c0:c1] = block_cc.to(cc.dtype)
        novl[:, c0:c1] = block_n.to(torch.int32)
    return Out(cc, novl)
