from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from .._dispatch import Accept
from .._ragged import Ragged
from . import Out, Params

DEVICE = "cuda"


def accepts(A: Tensor, q: Ragged, hkl: Ragged, indexed: Ragged, wavelength: Tensor, params: Params) -> Accept:
    if A.requires_grad or q.values.requires_grad:
        return Accept.none("an input needs gradients")
    if len(params.dofs) + 3 > 16:
        return Accept.none("more free parameters than the kernel holds")
    return Accept.all()


@lru_cache(maxsize=16)
def _tp(dofs: tuple, device: torch.device) -> Tensor:
    # TP[3 + l, :6] = column l of T: a constant table of the template
    TP = torch.zeros(16, 8, dtype=torch.float64)
    for col_index, col in enumerate(dofs):
        TP[3 + col_index, :6] = torch.tensor(col, dtype=torch.float64)
    return TP.to(device)


def run(A: Tensor, q: Ragged, hkl: Ragged, indexed: Ragged, wavelength: Tensor, params: Params) -> Out:
    from ...kernels.refine_cell import run_batch

    sizes = list(q.host().sizes)
    if A.shape[0] == 0:
        empty = torch.zeros(0, dtype=torch.float64, device=A.device)
        return Out(A.to(torch.float64), hkl, indexed, empty, empty.bool(), empty.bool())
    AO, hk, sl, OUT = run_batch(
        A,
        q.values,
        hkl.values,
        indexed.values.to(torch.bool),
        sizes,
        wavelength,
        _tp(params.dofs, A.device),
        3 + len(params.dofs),
        params.rounds,
        params.iters,
        params.q_tolerance,
        params.edge_tolerance,
        params.angle_tolerance,
    )
    dead = OUT[:, 2] > 0.5
    return Out(
        AO,
        Ragged(hk, q.offsets, sizes),
        Ragged(sl, q.offsets, sizes),
        OUT[:, 0],
        (OUT[:, 1] > 0.5) & ~dead,
        dead,
    )
