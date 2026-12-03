from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from ..io.cell import CellParams


@dataclass
class RefineResult:
    # A (K, 3, 3); rmsd, n_indexed, soft_score (K,); indexed (K, N); hkl (K, N, 3)
    A: Tensor
    rmsd: Tensor
    n_indexed: Tensor
    soft_score: Tensor
    indexed: Tensor
    hkl: Tensor
    history: Tensor


#: rounds of the cell refinement, with the hkl reassigned between them
CELL_ROUNDS = 2


def _axis_angle_to_rotation(omega: Tensor) -> Tensor:
    # Rodrigues: axis-angle (..., 3) to rotation (..., 3, 3)
    if omega.shape[-1] != 3:
        raise ValueError("omega must have last dim 3")
    batch = omega.shape[:-1]
    dtype, device = omega.dtype, omega.device
    # The clamp keeps R = I and dR/domega finite at omega = 0, where refinement starts
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True).clamp_min(1e-24)
    theta = theta_sq.sqrt()
    axis = omega / theta
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    W = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=dtype, device=device).expand(*batch, 3, 3)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    return eye + sin_t * W + (1.0 - cos_t) * (W @ W)


_EDGE = {"a": 0, "b": 1, "c": 2}
_ANGLE_OF_AXIS = {"a": 3, "b": 4, "c": 5}
_TIED_EDGE_TYPES = ("tetragonal", "hexagonal", "trigonal")


def _cell_dofs(cell: CellParams, dtype, device) -> tuple[Tensor, Tensor]:
    # Free parameters r of the lattice type: p = p0 + T @ r, T (6, m), angles in rad
    lt = (cell.lattice_type or "triclinic").lower()
    u = (cell.unique_axis or ("b" if lt == "monoclinic" else "c")).lower()
    cols: list[list[int]] = []
    if lt in ("cubic", "rhombohedral"):
        cols.append([0, 1, 2])
    elif lt in _TIED_EDGE_TYPES:
        ua = _EDGE.get(u, 2)
        cols.append([i for i in range(3) if i != ua])
        cols.append([ua])
    else:
        cols += [[0], [1], [2]]
    if lt == "monoclinic":
        cols.append([_ANGLE_OF_AXIS.get(u, 4)])
    elif lt == "rhombohedral":
        cols.append([3, 4, 5])
    elif lt not in ("orthorhombic", "cubic", *_TIED_EDGE_TYPES):
        cols += [[3], [4], [5]]
    T = torch.zeros(6, len(cols), dtype=dtype, device=device)
    for j, rows in enumerate(cols):
        T[rows, j] = 1.0
    p0 = torch.tensor(
        [cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma],
        dtype=dtype,
        device=device,
    )
    return T, p0


def _assign_hkls(
    A: Tensor, q: Tensor, q_tolerance: float, khat: Optional[Tensor] = None
) -> tuple[Tensor, Tensor]:
    # khat (N, 3), when given, drops the residual along the scattered beam from the test
    hkl = torch.round(q @ torch.linalg.inv(A).transpose(-1, -2))
    d = hkl @ A.transpose(-1, -2) - q
    if khat is not None:
        d = d - (d * khat).sum(-1, keepdim=True) * khat
    indexed = d.norm(dim=-1) < q_tolerance
    return hkl, indexed


def refine_cell(
    A: Tensor,
    q: Tensor,
    hkl: Tensor,
    indexed: Tensor,
    template: CellParams,
    q_tolerance: float,
    iters: int = 8,
    edge_tolerance: float = 0.05,
    angle_tolerance_rad: float = math.radians(3.0),
    wavelength: Optional[float] = None,
) -> Optional[tuple[Tensor, Tensor, Tensor, float, bool]]:
    # One crystal through the refine_cells step (probixi/steps/refine_cells):
    # (A, hkl, indexed, rmsd, improved), or None where the refinement is dead
    from ..steps._ragged import Ragged
    from ..steps.refine_cells import STEP, Params, dofs_of

    params = Params(
        dofs_of(template), q_tolerance, iters, CELL_ROUNDS, edge_tolerance, angle_tolerance_rad
    )
    n = [q.shape[0]]
    out = STEP(
        A[None],
        Ragged.from_sizes(q, n),
        Ragged.from_sizes(hkl, n),
        Ragged.from_sizes(indexed, n),
        torch.tensor([wavelength if wavelength and wavelength > 0 else 0.0], dtype=torch.float64, device=A.device),
        params,
    )
    rmsd, improved, dead = torch.stack(
        [out.rmsd.to(torch.float64), out.improved.to(torch.float64), out.dead.to(torch.float64)]
    ).flatten().tolist()
    if dead:
        return None
    return (
        out.A[0].to(A.dtype),
        out.hkl.values.to(torch.long),
        out.indexed.values,
        rmsd,
        bool(improved),
    )


def _assign_hkls_padded(
    A: Tensor,
    q_pad: Tensor,
    cand_mask: Tensor,
    obs_mask: Tensor,
    q_tolerance: float,
) -> tuple[Tensor, Tensor]:
    # A (F, K, 3, 3), q_pad (F, N, 3): hkl (F, K, N, 3) and inliers within q_tolerance
    A_inv = torch.linalg.inv(A)
    hkl_cont = torch.einsum("fkij,fnj->fkni", A_inv, q_pad)
    hkl = torch.round(hkl_cont).long()
    q_pred = torch.einsum("fkij,fknj->fkni", A, hkl.to(A.dtype))
    diff = q_pred - q_pad.unsqueeze(1)
    sq = (diff * diff).sum(dim=-1)
    indexed = sq < (q_tolerance**2)
    indexed = indexed & obs_mask.unsqueeze(1) & cand_mask.unsqueeze(-1)
    return hkl, indexed


def _empty_refine_result(device, dtype) -> RefineResult:
    return RefineResult(
        A=torch.zeros(0, 3, 3, dtype=dtype, device=device),
        rmsd=torch.zeros(0, dtype=dtype, device=device),
        n_indexed=torch.zeros(0, dtype=torch.long, device=device),
        soft_score=torch.zeros(0, dtype=dtype, device=device),
        indexed=torch.zeros(0, 0, dtype=torch.bool, device=device),
        hkl=torch.zeros(0, 0, 3, dtype=torch.long, device=device),
        history=torch.zeros(0, dtype=torch.float32),
    )


def refine_multiframe_known_B(
    A_init_per_frame: list[Tensor],
    q_obs_per_frame: list[Tensor],
    q_tolerance: float = 0.02,
    lr: float = 1e-3,
    max_iters: int = 200,
    reassign_every: int = 10,
    min_indexed: int = 6,
    weights_per_frame: Optional[list[Optional[Tensor]]] = None,
) -> list[RefineResult]:
    # the refine_orientations step (probixi/steps/refine_orientations)
    from ..steps.refine_orientations import STEP, Params

    F = len(A_init_per_frame)
    if F == 0:
        return []
    if len(q_obs_per_frame) != F:
        raise ValueError("A_init_per_frame and q_obs_per_frame must align")
    params = Params(q_tolerance, lr, max_iters, reassign_every, min_indexed)
    return list(STEP(A_init_per_frame, q_obs_per_frame, weights_per_frame, params))


def _refine_orientations_torch(
    A_init_per_frame: list[Tensor],
    q_obs_per_frame: list[Tensor],
    q_tolerance: float,
    lr: float,
    max_iters: int,
    reassign_every: int,
    min_indexed: int,
    weights_per_frame: Optional[list[Optional[Tensor]]],
) -> list[RefineResult]:
    # the reference: pads to (F, K_max) candidates and (F, N_max) peaks for one
    # batched Adam run
    F = len(A_init_per_frame)
    if F == 0:
        return []
    use_soft = weights_per_frame is not None

    K_per = [A.shape[0] for A in A_init_per_frame]
    N_per = [q.shape[0] for q in q_obs_per_frame]
    K_max, N_max = max(K_per) if K_per else 0, max(N_per) if N_per else 0
    device = A_init_per_frame[0].device
    dtype = A_init_per_frame[0].dtype
    if K_max == 0 or N_max == 0:
        return [_empty_refine_result(device, dtype) for _ in range(F)]

    A_anchor = torch.zeros(F, K_max, 3, 3, dtype=dtype, device=device)
    cand_mask = torch.zeros(F, K_max, dtype=torch.bool, device=device)
    q_pad = torch.zeros(F, N_max, 3, dtype=dtype, device=device)
    obs_mask = torch.zeros(F, N_max, dtype=torch.bool, device=device)
    w_pad = torch.zeros(F, N_max, dtype=dtype, device=device)
    eye = torch.eye(3, dtype=dtype, device=device)
    for f in range(F):
        K_f, N_f = K_per[f], N_per[f]
        A_anchor[f, :K_f] = A_init_per_frame[f]
        # Identity padding keeps inv(A) finite for absent candidates
        if K_f < K_max:
            A_anchor[f, K_f:] = eye
        cand_mask[f, :K_f] = True
        q_pad[f, :N_f] = q_obs_per_frame[f]
        obs_mask[f, :N_f] = True
        w_f = weights_per_frame[f] if weights_per_frame is not None else None
        if use_soft and w_f is not None:
            w_pad[f, :N_f] = w_f.to(dtype=dtype, device=device)
        else:
            w_pad[f, :N_f] = 1.0

    omega = torch.zeros(F, K_max, 3, dtype=dtype, device=device, requires_grad=True)
    optim = torch.optim.Adam([omega], lr=lr)

    history: list[float] = []
    with torch.no_grad():
        hkl, indexed = _assign_hkls_padded(
            A_anchor,
            q_pad,
            cand_mask,
            obs_mask,
            q_tolerance=q_tolerance,
        )
    hkl_dt = hkl.to(dtype)
    cand_mask_f = cand_mask.to(dtype)

    for step in range(max_iters):
        reassigned = step % reassign_every == 0 and step > 0
        if reassigned:
            with torch.no_grad():
                R = _axis_angle_to_rotation(omega)
                hkl, indexed = _assign_hkls_padded(
                    R @ A_anchor,
                    q_pad,
                    cand_mask,
                    obs_mask,
                    q_tolerance=q_tolerance,
                )
            hkl_dt = hkl.to(dtype)

        R = _axis_angle_to_rotation(omega)
        A_eff = R @ A_anchor
        q_pred = torch.einsum("fkij,fknj->fkni", A_eff, hkl_dt)
        residual = q_pred - q_pad.unsqueeze(1)
        sq = (residual * residual).sum(dim=-1)
        mask = indexed.to(dtype)
        # Weights each inlier residual by its detection posterior c_i
        wmask = mask * w_pad.unsqueeze(1) if use_soft else mask
        per_w = wmask.sum(dim=-1).clamp_min(1.0)
        per_loss = (sq * wmask).sum(dim=-1) / per_w
        # degen is constant in omega: it marks the loss history, not the gradient
        degen = (mask.sum(dim=-1) < min_indexed).to(dtype)
        per_loss = (per_loss + degen) * cand_mask_f
        loss = per_loss.sum()
        loss_val = float(loss.detach().item())
        history.append(loss_val)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

    with torch.no_grad():
        R = _axis_angle_to_rotation(omega)
        A_final = R @ A_anchor
        hkl, indexed = _assign_hkls_padded(
            A_final,
            q_pad,
            cand_mask,
            obs_mask,
            q_tolerance=q_tolerance,
        )
        q_pred = torch.einsum("fkij,fknj->fkni", A_final, hkl.to(dtype))
        sq = ((q_pred - q_pad.unsqueeze(1)) ** 2).sum(dim=-1)
        n_indexed = indexed.sum(dim=-1).long()
        mask = indexed.to(dtype)
        rmsd = torch.sqrt((sq * mask).sum(dim=-1) / n_indexed.clamp_min(1).to(dtype))
        # c-weighted inlier sum, used to rank candidates
        if use_soft:
            soft_score = (mask * w_pad.unsqueeze(1)).sum(dim=-1)
        else:
            soft_score = n_indexed.to(dtype)

    history_tensor = torch.tensor(history, dtype=torch.float32)
    results: list[RefineResult] = []
    for f in range(F):
        K_f, N_f = K_per[f], N_per[f]
        results.append(
            RefineResult(
                A=A_final[f, :K_f].detach(),
                rmsd=rmsd[f, :K_f],
                n_indexed=n_indexed[f, :K_f],
                soft_score=soft_score[f, :K_f],
                indexed=indexed[f, :K_f, :N_f],
                hkl=hkl[f, :K_f, :N_f],
                history=history_tensor,
            )
        )
    return results
