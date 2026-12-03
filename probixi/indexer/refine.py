from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from ..io.cell import CellParams


@dataclass
class RefineResult:
    # A (K, 3, 3); rmsd, n_indexed, soft_score (K,); indexed (K, N); hkl (K, N, 3);
    # history (max_iters,): the loss summed over the frame's candidates per step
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
    # the refine_orientations step (probixi/steps/refine_orientations) on lists
    # of frames: one RefineResult per frame, its tensors views of the step's runs
    from ..steps.refine_orientations import STEP, Params, pack, unpack

    F = len(A_init_per_frame)
    if F == 0:
        return []
    if len(q_obs_per_frame) != F:
        raise ValueError("A_init_per_frame and q_obs_per_frame must align")
    params = Params(q_tolerance, lr, max_iters, reassign_every, min_indexed)
    A, q, w = pack(A_init_per_frame, q_obs_per_frame, weights_per_frame)
    return unpack(STEP(A, q, w, params), q.sizes)
