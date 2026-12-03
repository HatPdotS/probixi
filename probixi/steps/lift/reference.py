from __future__ import annotations

import torch
from torch import Tensor

from ...indexer.forward import _lab_xy
from . import Out


def lift(pos: Tensor, bases: Tensor, consts: Tensor) -> Out:
    bc_row, bc_col, pix_A, clen_A, wavelength_A = consts.unbind()
    xy = _lab_xy(pos, bc_row, bc_col, bases) * pix_A
    sq = xy * xy
    r = torch.sqrt(sq[:, 0] + sq[:, 1] + clen_A * clen_A)
    inv_lambda = 1.0 / wavelength_A
    qz = (clen_A / r - 1.0) * inv_lambda
    return Out(torch.cat([(xy / r[:, None]) * inv_lambda, qz[:, None]], dim=-1))
