from __future__ import annotations

import math
from typing import Callable, Optional

import torch
from torch import Tensor

from ...indexer.refine import _axis_angle_to_rotation
from ...indexer.seed import _rotations_mapping, _target_axis
from .._ragged import Ragged
from . import Out, Params, count

TWO_PI = 2.0 * math.pi


def seed(q: Ragged, weights: Optional[Ragged], B_target: Tensor, params: Params = Params()) -> Out:
    return drive(q, weights, B_target, params, fitness, scores)


def drive(
    q: Ragged,
    weights: Optional[Ragged],
    B_target: Tensor,
    params: Params,
    fitness_of: Callable,
    scores_of: Callable,
) -> Out:
    # sphere_seed_candidates for every frame, the frames' peaks padded and masked.
    # The two passes over every (direction or candidate, peak) pair are
    # fitness_of and scores_of; the Triton backend passes its kernels, which
    # reproduce them exactly, and shares the rest.
    sizes = list(q.host().sizes)
    F = len(sizes)
    dev, out_dtype = q.values.device, q.values.dtype
    work = torch.float32
    K = max([count(params, n) for n in sizes] + [0])
    A_out = torch.zeros((F, K, 3, 3), dtype=out_dtype, device=dev)
    if F == 0 or K == 0:
        return Out(A_out)
    Nmax = max(sizes)
    sizes_t = torch.tensor(sizes, device=dev)
    frame = torch.repeat_interleave(torch.arange(F, device=dev), sizes_t, output_size=q.values.shape[0])
    row = torch.arange(q.values.shape[0], device=dev) - q.offsets[:-1][frame]
    qp = torch.zeros((F, Nmax, 3), dtype=work, device=dev)
    qp[frame, row] = q.values.to(work)
    real = torch.zeros((F, Nmax), dtype=work, device=dev)
    real[frame, row] = 1.0
    if weights is None:
        w = real
        total = sizes_t.to(work)  # cos.mean: over the real peaks
    else:
        w = torch.zeros((F, Nmax), dtype=work, device=dev)
        w[frame, row] = weights.values.to(work)
        total = w.sum(1).clamp_min(1e-12)
    B = B_target.to(device=dev, dtype=work)
    a_hat, La_dirs, dirs = _target_axis(B_target, dev, work, params.n_directions)
    fit = fitness_of(La_dirs, qp, w, total, sizes_t)
    M = min(2 * params.top_directions, dirs.shape[0])
    top_dirs = dirs[torch.topk(fit, k=M, dim=1).indices]  # (F, M, 3)
    R0 = _rotations_mapping(a_hat, top_dirs.reshape(-1, 3)).reshape(F, M, 3, 3)
    S = params.n_spin
    thetas = torch.arange(S, device=dev, dtype=work) * (2.0 * math.pi / S)
    R_spin = _axis_angle_to_rotation(top_dirs[:, :, None, :] * thetas.view(1, 1, S, 1))  # (F, M, S, 3, 3)
    A_cand = (R_spin @ R0[:, :, None] @ B).reshape(F, M * S, 3, 3)
    A_inv = torch.linalg.inv_ex(A_cand)[0]
    sc = scores_of(A_cand, A_inv, qp, w, sizes_t, params.q_tolerance)
    keep = torch.topk(sc, k=min(params.top_k, M * S), dim=1).indices
    picked = torch.gather(A_cand, 1, keep[:, :, None, None].expand(-1, -1, 3, 3))
    A_out[:, : picked.shape[1]] = picked.to(out_dtype)
    return Out(A_out)


def _wide(x: Tensor) -> Tensor:
    # the sums' dtype: float64, in which float32 weights add exactly in any order;
    # float32 on MPS, which has no float64 (and no kernels to agree with)
    return x if x.device.type == "mps" else x.double()


def _dot(M: Tensor, i: int, v: Tensor) -> Tensor:
    # row i of M times v, as (M_i0 v_0 + M_i1 v_1) + M_i2 v_2 in float32
    return (M[..., i, 0] * v[..., 0] + M[..., i, 1] * v[..., 1]) + M[..., i, 2] * v[..., 2]


def fitness(La: Tensor, qp: Tensor, w: Tensor, total: Tensor, sizes: Tensor) -> Tensor:
    """(F, D) float64 (float32 on MPS): each frame's sum over its peaks of ``w cos(2 pi La_d . q)``
    over ``total``. Products in float32 in a fixed order, the sum in float64
    (padded peaks have weight 0)."""
    proj = (La[None, :, None, 0] * qp[:, None, :, 0] + La[None, :, None, 1] * qp[:, None, :, 1]) + La[
        None, :, None, 2
    ] * qp[:, None, :, 2]  # (F, D, N)
    terms = torch.cos(TWO_PI * proj) * w[:, None, :]
    return _wide(terms).sum(2) / _wide(total)[:, None]


def scores(A: Tensor, A_inv: Tensor, qp: Tensor, w: Tensor, sizes: Tensor, q_tolerance: float) -> Tensor:
    """(F, C) float64 (float32 on MPS): each candidate's induced inlier weight, the weight of the
    peaks with ``|A round(A^-1 q) - q| < q_tolerance`` (_induced_inlier_counts),
    in float32 in a fixed order, summed in float64: the sum of float32 weights
    is then exact, whatever the order."""
    q = qp[:, None]  # (F, 1, N, 3)
    Ai, Ac = A_inv[:, :, None], A[:, :, None]  # (F, C, 1, 3, 3)
    h = torch.stack([torch.round(_dot(Ai, i, q)) for i in range(3)], -1)  # (F, C, N, 3)
    d0, d1, d2 = (_dot(Ac, i, h) - q[..., i] for i in range(3))
    sq = (d0 * d0 + d1 * d1) + d2 * d2
    matched = sq < q_tolerance**2
    return _wide(torch.where(matched, w[:, None, :], 0.0)).sum(-1)
