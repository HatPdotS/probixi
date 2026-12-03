from __future__ import annotations

import torch
from torch import Tensor

from ...indexer.forward import _project_to_panels
from . import Out


def project(q: Tensor, bases: Tensor, consts: Tensor) -> Out:
    # intersects S = lambda q + s0 with the plane z = clen
    bc_row, bc_col, pix_A, clen_A, wavelength_A = consts.unbind()
    inv_lambda = 1.0 / wavelength_A
    Sx = q[:, 0] / inv_lambda
    Sy = q[:, 1] / inv_lambda
    Sz = q[:, 2] / inv_lambda + 1.0
    scale = clen_A / Sz.clamp_min(1e-30)
    x_pix = (Sx * scale) / pix_A
    y_pix = (Sy * scale) / pix_A
    if bases.shape[0] == 0:
        return Out(torch.stack([y_pix + bc_row, x_pix + bc_col], dim=-1))
    return Out(_project_to_panels(x_pix, y_pix, Sz > 0, bases))
