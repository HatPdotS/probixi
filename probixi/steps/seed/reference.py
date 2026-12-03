from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from ...indexer.refine import _axis_angle_to_rotation
from ...indexer.seed import _rotations_mapping, _target_axis
from .._ragged import Ragged
from . import Out, Params, count


def seed(q: Ragged, weights: Optional[Ragged], B_target: Tensor, params: Params = Params()) -> Out:
    # sphere_seed_candidates for every frame, the frames' peaks padded and masked
    sizes = list(q.host().sizes)
    F = len(sizes)
    dev, out_dtype = q.values.device, q.values.dtype
    work = torch.float32
    K = max([count(params, n) for n in sizes] + [0])
    A_out = torch.zeros((F, K, 3, 3), dtype=out_dtype, device=dev)
    if F == 0 or K == 0:
        return Out(A_out)
    Nmax = max(sizes)
    frame = torch.repeat_interleave(torch.arange(F, device=dev), torch.tensor(sizes, device=dev), output_size=q.values.shape[0])
    row = torch.arange(q.values.shape[0], device=dev) - q.offsets[:-1][frame]
    qp = torch.zeros((F, Nmax, 3), dtype=work, device=dev)
    qp[frame, row] = q.values.to(work)
    real = torch.zeros((F, Nmax), dtype=work, device=dev)
    real[frame, row] = 1.0
    if weights is None:
        w = real
        total = torch.tensor(sizes, dtype=work, device=dev)  # cos.mean: over the real peaks
    else:
        w = torch.zeros((F, Nmax), dtype=work, device=dev)
        w[frame, row] = weights.values.to(work)
        total = w.sum(1).clamp_min(1e-12)
    B = B_target.to(device=dev, dtype=work)
    a_hat, La_dirs, dirs = _target_axis(B_target, dev, work, params.n_directions)
    proj = torch.einsum("dk,fnk->fdn", La_dirs, qp)
    fitness = (torch.cos(2.0 * math.pi * proj) * w[:, None, :]).sum(2) / total[:, None]
    M = min(2 * params.top_directions, dirs.shape[0])
    top_dirs = dirs[torch.topk(fitness, k=M, dim=1).indices]  # (F, M, 3)
    R0 = _rotations_mapping(a_hat, top_dirs.reshape(-1, 3)).reshape(F, M, 3, 3)
    S = params.n_spin
    thetas = torch.arange(S, device=dev, dtype=work) * (2.0 * math.pi / S)
    R_spin = _axis_angle_to_rotation(top_dirs[:, :, None, :] * thetas.view(1, 1, S, 1))  # (F, M, S, 3, 3)
    A_cand = (R_spin @ R0[:, :, None] @ B).reshape(F, M * S, 3, 3)
    # induced inlier weight of every candidate (_induced_inlier_counts)
    A_inv = torch.linalg.inv_ex(A_cand)[0]
    hkl = torch.round(torch.einsum("fcij,fnj->fcni", A_inv, qp))
    diff = torch.einsum("fcij,fcnj->fcni", A_cand, hkl) - qp[:, None]
    matched = ((diff * diff).sum(-1) < params.q_tolerance**2).to(work)
    scores = (matched * w[:, None, :]).sum(-1)
    keep = torch.topk(scores, k=min(params.top_k, M * S), dim=1).indices
    picked = torch.gather(A_cand, 1, keep[:, :, None, None].expand(-1, -1, 3, 3))
    A_out[:, : picked.shape[1]] = picked.to(out_dtype)
    return Out(A_out)
