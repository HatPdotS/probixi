"""The torch reference of refine_orientations: autograd and torch's Adam on a
padding of every frame to the batch's most candidates and peaks.

Vectorised over frames and free of host syncs: the padding and the cut back
into runs are scatters and gathers with indices computed on the device, the
inverse is ``inv_ex`` (no error check), and the loss history stays a tensor.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ...indexer.refine import _axis_angle_to_rotation
from .._ragged import Ragged
from . import Out, Params, pairs


def _assign_hkls_padded(
    A: Tensor, q_pad: Tensor, cand_mask: Tensor, obs_mask: Tensor, q_tolerance: float
) -> tuple[Tensor, Tensor]:
    # A (F, K, 3, 3), q_pad (F, N, 3): hkl (F, K, N, 3) and inliers within q_tolerance;
    # inv_ex: no error check, so no sync
    A_inv = torch.linalg.inv_ex(A).inverse
    hkl_cont = torch.einsum("fkij,fnj->fkni", A_inv, q_pad)
    hkl = torch.round(hkl_cont).long()
    q_pred = torch.einsum("fkij,fknj->fkni", A, hkl.to(A.dtype))
    diff = q_pred - q_pad.unsqueeze(1)
    sq = (diff * diff).sum(dim=-1)
    indexed = sq < (q_tolerance**2)
    indexed = indexed & obs_mask.unsqueeze(1) & cand_mask.unsqueeze(-1)
    return hkl, indexed


def _rows(offsets: Tensor, total: int) -> tuple[Tensor, Tensor]:
    # the run of each of `total` rows and its index within the run
    rows = torch.arange(total, device=offsets.device)
    run = torch.searchsorted(offsets[1:], rows, right=True)
    return run, rows - offsets[run]


def refine_orientations(A: Ragged, q: Ragged, weights: Optional[Ragged], params: Params) -> Out:
    A, q = A.host(), q.host()
    F = len(A)
    if len(q) != F or (weights is not None and len(weights) != F):
        raise ValueError("candidates, peaks and weights must have one run per frame")
    dtype, device = A.values.dtype, A.values.device
    C, N = A.values.shape[0], q.values.shape[0]
    K_max, N_max = max(A.sizes, default=0), max(q.sizes, default=0)
    pair_sizes, pair_offsets = pairs(A, q)

    cf, ck = _rows(A.offsets, C)
    qf, qn = _rows(q.offsets, N)
    eye = torch.eye(3, dtype=dtype, device=device)
    # identity padding keeps the inverse finite for absent candidates
    A_anchor = eye.expand(F, K_max, 3, 3).clone()
    A_anchor[cf, ck] = A.values
    # masks from the run lengths (a scalar written by index would be a host copy)
    cand_mask = torch.arange(K_max, device=device) < (A.offsets[1:] - A.offsets[:-1])[:, None]
    obs_mask = torch.arange(N_max, device=device) < (q.offsets[1:] - q.offsets[:-1])[:, None]
    q_pad = torch.zeros(F, N_max, 3, dtype=dtype, device=device)
    q_pad[qf, qn] = q.values.to(dtype)
    use_soft = weights is not None
    if use_soft:
        w_pad = torch.zeros(F, N_max, dtype=dtype, device=device)
        w_pad[qf, qn] = weights.values.to(dtype)
    else:
        w_pad = obs_mask.to(dtype)

    omega = torch.zeros(F, K_max, 3, dtype=dtype, device=device, requires_grad=True)
    optim = torch.optim.Adam([omega], lr=params.lr)
    history: list[Tensor] = []
    with torch.no_grad():
        hkl, indexed = _assign_hkls_padded(A_anchor, q_pad, cand_mask, obs_mask, params.q_tolerance)
    hkl_dt = hkl.to(dtype)
    cand_mask_f = cand_mask.to(dtype)

    for step in range(params.max_iters):
        if params.reassign_every > 0 and step > 0 and step % params.reassign_every == 0:
            with torch.no_grad():
                R = _axis_angle_to_rotation(omega)
                hkl, indexed = _assign_hkls_padded(R @ A_anchor, q_pad, cand_mask, obs_mask, params.q_tolerance)
            hkl_dt = hkl.to(dtype)

        R = _axis_angle_to_rotation(omega)
        A_eff = R @ A_anchor
        q_pred = torch.einsum("fkij,fknj->fkni", A_eff, hkl_dt)
        residual = q_pred - q_pad.unsqueeze(1)
        sq = (residual * residual).sum(dim=-1)
        mask = indexed.to(dtype)
        # each inlier's residual weighted by its detection posterior
        wmask = mask * w_pad.unsqueeze(1) if use_soft else mask
        per_w = wmask.sum(dim=-1).clamp_min(1.0)
        per_loss = (sq * wmask).sum(dim=-1) / per_w
        # degen is constant in omega: it marks the loss history, not the gradient
        degen = (mask.sum(dim=-1) < params.min_indexed).to(dtype)
        per_loss = (per_loss + degen) * cand_mask_f
        loss = per_loss.sum()
        history.append(per_loss.detach().sum(dim=-1))

        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

    with torch.no_grad():
        R = _axis_angle_to_rotation(omega)
        A_final = R @ A_anchor
        hkl, indexed = _assign_hkls_padded(A_final, q_pad, cand_mask, obs_mask, params.q_tolerance)
        q_pred = torch.einsum("fkij,fknj->fkni", A_final, hkl.to(dtype))
        sq = ((q_pred - q_pad.unsqueeze(1)) ** 2).sum(dim=-1)
        n_indexed = indexed.sum(dim=-1).long()
        mask = indexed.to(dtype)
        rmsd = torch.sqrt((sq * mask).sum(dim=-1) / n_indexed.clamp_min(1).to(dtype))
        # the c-weighted inlier sum ranks the candidates
        soft_score = (mask * w_pad.unsqueeze(1)).sum(dim=-1) if use_soft else n_indexed.to(dtype)

        # back to runs: candidates of each frame, then (candidate, peak) pairs
        pf, pl = _rows(pair_offsets, sum(pair_sizes))
        n_of = (q.offsets[1:] - q.offsets[:-1])[pf]
        pk = torch.div(pl, n_of.clamp_min(1), rounding_mode="floor")
        pn = pl - pk * n_of
        hist = torch.stack(history, -1) if history else torch.zeros(F, 0, dtype=dtype, device=device)

    def per_cand(x: Tensor) -> Ragged:
        return Ragged(x[cf, ck], A.offsets, A.sizes)

    def per_pair(x: Tensor) -> Ragged:
        return Ragged(x[pf, pk, pn], pair_offsets, pair_sizes)

    return Out(
        per_cand(A_final.detach()),
        per_cand(rmsd),
        per_cand(n_indexed),
        per_cand(soft_score),
        per_pair(indexed),
        per_pair(hkl),
        hist,
    )
