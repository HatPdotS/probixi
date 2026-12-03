from __future__ import annotations

import torch
from torch import Tensor

from . import Out, Params


def predict(A: Tensor, box: Tensor, q_max: Tensor, eta: Tensor, wavelength: Tensor, params: Params = Params()) -> Out:
    # predict_reflections' tests, every crystal against the shared box at once
    dtype = A.dtype
    q = torch.matmul(box.to(dtype), A.transpose(-1, -2))  # (C, M, 3): (A hkl^T)^T per crystal
    qn = torch.linalg.vector_norm(q, dim=-1)
    wl = wavelength.to(dtype)[:, None]
    S = q * wl[..., None]
    Sz = S[..., 2] + 1.0
    eps = torch.sqrt(S[..., 0] ** 2 + S[..., 1] ** 2 + Sz * Sz) - 1.0
    rho = params.r_size + 0.5 * eta.to(dtype)[:, None] * qn + 0.5 * wl * params.bandwidth * qn * qn
    tol = (wl * params.predict_sigma * rho).clamp_min(params.partiality_threshold)
    keep = (qn <= q_max.to(dtype)[:, None]) & (Sz > 0) & (eps.abs() < tol)
    return Out(keep, q, qn)
