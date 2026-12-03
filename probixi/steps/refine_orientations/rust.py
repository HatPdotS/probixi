from __future__ import annotations

from typing import Optional

import torch

from .._dispatch import Accept
from .._native import has, threads
from .._ragged import Ragged
from . import Out, Params, pairs

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("refine_orientations_f32")


def accepts(A: Ragged, q: Ragged, weights: Optional[Ragged], params: Params) -> Accept:
    # dtype and gradients only: the kernel takes frames of every size
    dtype = A.values.dtype
    if dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{dtype}: the kernel computes in float32 or float64")
    if q.values.dtype != dtype:
        return Accept.none("candidates and peaks of different dtypes")
    for t in [A.values, q.values] + ([weights.values] if weights is not None else []):
        if t.requires_grad:
            return Accept.none("an input needs gradients")
    return Accept.all()


def run(A: Ragged, q: Ragged, weights: Optional[Ragged], params: Params) -> Out:
    import probixi_native

    A, q = A.host(), q.host()
    if len(q) != len(A) or (weights is not None and len(weights) != len(A)):
        raise ValueError("candidates, peaks and weights must have one run per frame")
    dtype = A.values.dtype
    fn = probixi_native.refine_orientations_f32 if dtype == torch.float32 else probixi_native.refine_orientations_f64
    w = weights.values.detach().to(dtype).contiguous().numpy() if weights is not None else None
    AO, rmsd, n_indexed, soft, indexed, hkl, history = fn(
        A.values.detach().reshape(-1, 9).contiguous().numpy(),
        A.offsets.contiguous().numpy(),
        q.values.detach().contiguous().numpy(),
        q.offsets.contiguous().numpy(),
        w,
        float(params.q_tolerance),
        float(params.lr),
        max(int(params.max_iters), 0),
        int(params.reassign_every),
        int(params.min_indexed),
        threads(),
    )
    pair_sizes, pair_offsets = pairs(A, q)

    def per_cand(x):
        return Ragged(torch.from_numpy(x), A.offsets, A.sizes)

    return Out(
        per_cand(AO),
        per_cand(rmsd),
        per_cand(n_indexed),
        per_cand(soft),
        Ragged(torch.from_numpy(indexed), pair_offsets, pair_sizes),
        Ragged(torch.from_numpy(hkl), pair_offsets, pair_sizes),
        torch.from_numpy(history),
    )
