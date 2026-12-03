from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Params

DEVICE = "cuda"
#: most candidates and peaks per frame the kernel takes: main's cap, a defect
#: of the kernel that goes when it loops over chunks of peaks (A′1)
CAP = 128


def accepts(A: list[Tensor], q: list[Tensor], weights: Optional[list], params: Params) -> Accept:
    # all or nothing, as on main: one frame the kernel cannot take sends the batch on
    if params.max_iters <= 0 or params.reassign_every <= 0:
        return Accept.none("max_iters and reassign_every must be positive")
    if weights is not None and len(weights) != len(A):
        return Accept.none("weights do not match the frames")
    if any(a.shape[1:] != (3, 3) for a in A) or any(p.shape[1:] != (3,) for p in q):
        return Accept.none("malformed candidate or peak arrays")
    if any(len(a) == 0 for a in A) or any(len(p) == 0 for p in q):
        return Accept.none("a frame without candidates or peaks")
    if any(len(a) > CAP for a in A):
        return Accept.none(f"a frame with more than {CAP} candidates in the batch")
    if any(len(p) > CAP for p in q):
        return Accept.none(f"a frame with more than {CAP} peaks in the batch")
    device = A[0].device
    for t in (*A, *q):
        if t.dtype != torch.float32:
            return Accept.none(f"{t.dtype}: the kernel computes in float32")
        if t.requires_grad:
            return Accept.none("an input needs gradients")
        if t.device != device:
            return Accept.none("inputs on more than one device")
    return Accept.all()


def run(A: list[Tensor], q: list[Tensor], weights: Optional[list], params: Params):
    from ...kernels.refine import refine_triton

    return refine_triton(
        A,
        q,
        q_tolerance=params.q_tolerance,
        lr=params.lr,
        max_iters=params.max_iters,
        reassign_every=params.reassign_every,
        min_indexed=params.min_indexed,
        weights_per_frame=weights,
    )
