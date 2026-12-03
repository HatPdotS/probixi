from __future__ import annotations

from typing import Optional

import torch

from .._dispatch import Accept
from .._ragged import Ragged
from . import Out, Params, pairs

DEVICE = "cuda"


def accepts(A: Ragged, q: Ragged, weights: Optional[Ragged], params: Params) -> Accept:
    # dtype, device and gradients only: the kernel takes frames of every size
    tensors = [A.values, q.values] + ([weights.values] if weights is not None else [])
    for t in tensors[:2]:
        if t.dtype != torch.float32:
            return Accept.none(f"{t.dtype}: the kernel computes in float32")
    for t in tensors:
        if t.requires_grad:
            return Accept.none("an input needs gradients")
        if t.device != A.values.device:
            return Accept.none("inputs on more than one device")
    if A.values.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    return Accept.all()


def run(A: Ragged, q: Ragged, weights: Optional[Ragged], params: Params) -> Out:
    from ...kernels.refine import refine_triton

    A, q = A.host(), q.host()
    if len(q) != len(A) or (weights is not None and len(weights) != len(A)):
        raise ValueError("candidates, peaks and weights must have one run per frame")
    pair_sizes, pair_offsets = pairs(A, q)
    AO, rmsd, soft, n_indexed, indexed, hkl, history = refine_triton(
        A.values.reshape(-1, 9),
        A.offsets,
        q.values,
        q.offsets,
        weights.values.to(torch.float32) if weights is not None else None,
        pair_offsets,
        sum(pair_sizes),
        max(q.sizes, default=0),
        q_tolerance=params.q_tolerance,
        lr=params.lr,
        max_iters=params.max_iters,
        reassign_every=params.reassign_every,
        min_indexed=params.min_indexed,
    )

    def per_cand(x):
        return Ragged(x, A.offsets, A.sizes)

    return Out(
        per_cand(AO),
        per_cand(rmsd),
        per_cand(n_indexed),
        per_cand(soft),
        Ragged(indexed, pair_offsets, pair_sizes),
        Ragged(hkl, pair_offsets, pair_sizes),
        history,
    )
