from __future__ import annotations

import torch
from torch import Tensor

from . import Out, Params

F64 = torch.float64


def cell_check(A: Tensor, params: Params) -> Out:
    # B_to_cell: the direct axes are the columns of (A^T)^-1, in A's dtype
    M, info = torch.linalg.inv_ex(A.transpose(-1, -2))
    av, bv, cv = M[..., :, 0], M[..., :, 1], M[..., :, 2]
    a, b, c = (torch.linalg.vector_norm(v, dim=-1).to(F64) for v in (av, bv, cv))
    bc, ac, ab = ((x * y).sum(-1).to(F64) for x, y in ((bv, cv), (av, cv), (av, bv)))
    cosines = torch.stack([bc / (b * c), ac / (a * c), ab / (a * b)], -1)
    valid = (info == 0) & torch.isfinite(cosines).all(-1) & (cosines.abs() <= 1.0).all(-1)
    angles = cosines.clamp(-1.0, 1.0).acos()
    cell = torch.cat([torch.stack([a, b, c], -1), angles], -1)

    # cell_to_B: B = M^-T with a along x and b in the xy plane, computed in float64
    # and inverted in A's dtype
    al, be, ga = angles.unbind(-1)
    ca, cb, cg, sg = al.cos(), be.cos(), ga.cos(), ga.sin()
    valid &= sg.abs() >= 1e-12
    sg_safe = torch.where(valid, sg, torch.ones_like(sg))
    cx = c * cb
    cy = c * (ca - cb * cg) / sg_safe
    cz2 = c * c - cx * cx - cy * cy
    valid &= cz2 > 0.0
    zero = torch.zeros_like(a)
    Mc = torch.stack(
        [torch.stack([a, b * cg, cx], -1),
         torch.stack([zero, b * sg, cy], -1),
         torch.stack([zero, zero, cz2.clamp_min(0.0).sqrt()], -1)],
        -2,
    )
    eye = torch.eye(3, dtype=A.dtype, device=A.device)
    Mc = torch.where(valid[:, None, None], Mc.to(A.dtype), eye)
    Minv, info_m = torch.linalg.inv_ex(Mc)
    B = Minv.transpose(-1, -2)
    Binv, info_b = torch.linalg.inv_ex(B)
    U = A @ Binv
    valid &= (info_m == 0) & (info_b == 0)

    # the match is independent of axis labelling: sorted edges and angles
    target = torch.tensor(params.target, dtype=F64, device=A.device)
    edges_t = torch.sort(target[:3]).values
    angles_t = torch.sort(target[3:]).values
    edges_o = torch.sort(cell[:, :3], dim=-1).values
    angles_o = torch.sort(cell[:, 3:], dim=-1).values
    match = (
        valid
        & ((edges_o - edges_t).abs() / edges_t <= params.edge_tolerance).all(-1)
        & ((angles_o - angles_t).abs() <= params.angle_tolerance).all(-1)
    )
    return Out(cell, B, U, valid, match)
