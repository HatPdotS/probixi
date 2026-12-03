from __future__ import annotations

import torch
from torch import Tensor

from . import Out, Params, targets

F64 = torch.float64


def _on(values: tuple, device: torch.device) -> Tensor:
    # host floats to a float64 tensor on the device, without a host sync
    t = torch.tensor(values, dtype=F64)
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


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

    # the match is independent of axis labelling: sorted edges and angles (the
    # target's sorted on the host)
    edges, angles_ = targets(params)
    edges_t, angles_t = _on(edges, A.device), _on(angles_, A.device)
    edges_o = torch.sort(cell[:, :3], dim=-1).values
    angles_o = torch.sort(cell[:, 3:], dim=-1).values
    match = (
        valid
        & ((edges_o - edges_t).abs() / edges_t <= params.edge_tolerance).all(-1)
        & ((angles_o - angles_t).abs() <= params.angle_tolerance).all(-1)
    )
    return Out(cell, B, U, valid, match)
