from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from .._ragged import Ragged
from . import Out, Params

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("refine_cells_f32") or has("refine_cells_f64")


def accepts(A: Tensor, q: Ragged, hkl: Ragged, indexed: Ragged, wavelength: Tensor, params: Params) -> Accept:
    if q.values.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{q.values.dtype}: the kernel takes float32 or float64 peaks")
    if A.requires_grad or q.values.requires_grad:
        return Accept.none("an input needs gradients")
    return Accept.all()


def run(A: Tensor, q: Ragged, hkl: Ragged, indexed: Ragged, wavelength: Tensor, params: Params) -> Out:
    import probixi_native

    sizes = q.host().sizes
    values = q.values.contiguous()
    fn = probixi_native.refine_cells_f32 if values.dtype == torch.float32 else probixi_native.refine_cells_f64
    A_out, hkl_out, sel_out, rmsd, improved, dead = fn(
        A.detach().to(torch.float64).contiguous().numpy(),
        values.numpy(),
        q.offsets.to(torch.int64).contiguous().numpy(),
        hkl.values.to(torch.int64).contiguous().numpy(),
        indexed.values.to(torch.bool).contiguous().numpy(),
        wavelength.to(torch.float64).contiguous().numpy(),
        np.asarray(params.dofs, dtype=np.float64).reshape(-1, 6),
        float(params.q_tolerance),
        int(params.iters),
        int(params.rounds),
        float(params.edge_tolerance),
        float(params.angle_tolerance),
        threads(),
    )
    return Out(
        torch.from_numpy(A_out),
        Ragged(torch.from_numpy(hkl_out), q.offsets, sizes),
        Ragged(torch.from_numpy(sel_out), q.offsets, sizes),
        torch.from_numpy(rmsd),
        torch.from_numpy(improved),
        torch.from_numpy(dead),
    )
