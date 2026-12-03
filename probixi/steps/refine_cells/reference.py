"""The torch reference of refine_cells: float64, vectorised over crystals.

The math of kernels/refine_cell.py: the round's loss is quadratic in A,
const + 2 P.dA + dA.Q dA, so each step's candidate is scored exactly without
another pass over the peaks.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .._ragged import Ragged
from . import Out, Params

F64 = torch.float64


def _skew(v: Tensor) -> Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).unflatten(-1, (3, 3))


def _rotation(w: Tensor):
    # Rodrigues rotation of w and the left-Jacobian cross matrices of its derivative
    t2 = w.square().sum(-1).clamp_min(1e-24)
    t = t2.sqrt()
    half = torch.sin(0.5 * t)
    a = torch.sin(t) / t
    b = 2.0 * half * half / t2
    c = torch.where(t < 0.3, 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0, (t - torch.sin(t)) / (t2 * t))
    K = _skew(w)
    K2 = K @ K
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    R = eye + a[:, None, None] * K + b[:, None, None] * K2
    J = eye + b[:, None, None] * K + c[:, None, None] * K2
    return R, _skew(J.transpose(-1, -2))


def _cell_basis(p: Tensor, T: Tensor):
    # lower triangular B = M^-T, and G_l = -dM_l^T so that dB_l = B G_l B
    a, b, c, al, be, ga = p.unbind(-1)
    ca, cb, cg = al.cos(), be.cos(), ga.cos()
    sa, sb, sg = al.sin(), be.sin(), ga.sin()
    qy = (ca - cb * cg) / sg
    cx = c * cb
    cy = c * qy
    cz2 = c * c - cx * cx - cy * cy
    live = cz2 >= 1e-12
    cz = torch.where(live, cz2.clamp_min(1e-12).sqrt(), torch.full_like(cz2, 1e-6))
    zero, one = torch.zeros_like(a), torch.ones_like(a)
    B = torch.stack(
        [1.0 / a, zero, zero, -cg / (a * sg), 1.0 / (b * sg), zero,
         (cg * cy - cx * sg) / (a * sg * cz), -cy / (b * sg * cz), 1.0 / cz],
        -1,
    ).unflatten(-1, (3, 3))
    dcy_al = -c * sa / sg
    dcy_be = c * sb * cg / sg
    dcy_ga = c * (cb - ca * cg) / (sg * sg)
    dcx_be = -c * sb
    dcz = torch.stack(
        [c - cx * cb - cy * qy, -cy * dcy_al, -(cx * dcx_be + cy * dcy_be), -cy * dcy_ga], -1
    ) / cz[:, None]
    d0, d1, d2, d3 = torch.where(live[:, None], dcz, 0.0).unbind(-1)
    dM = torch.stack(
        [
            torch.stack([one, zero, zero, zero, zero, zero, zero, zero, zero], -1),
            torch.stack([zero, cg, zero, zero, sg, zero, zero, zero, zero], -1),
            torch.stack([zero, zero, cb, zero, zero, qy, zero, zero, d0], -1),
            torch.stack([zero, zero, zero, zero, zero, dcy_al, zero, zero, d1], -1),
            torch.stack([zero, zero, dcx_be, zero, zero, dcy_be, zero, zero, d2], -1),
            torch.stack([zero, -b * sg, zero, zero, b * cg, dcy_ga, zero, zero, d3], -1),
        ],
        -2,
    ).unflatten(-1, (3, 3))
    return B, -torch.einsum("kl,ckij->clji", T, dM)


def _model(x: Tensor, U0: Tensor, p0: Tensor, T: Tensor):
    R, cross = _rotation(x[:, :3])
    B, G = _cell_basis(p0 + x[:, 3:] @ T.T, T)
    A = R @ (U0 @ B)
    D = torch.cat([(cross @ A[:, None]).flatten(-2), (A[:, None] @ (G @ B[:, None])).flatten(-2)], 1)
    return A, D


def _pad_index(sizes, n_max, device):
    # flat positions of each crystal's peaks in a (C, n_max) padding, from host sizes
    s = torch.tensor(sizes, dtype=torch.int64)
    starts = torch.cumsum(s, 0) - s
    crystal = torch.repeat_interleave(torch.arange(len(sizes)), s)
    within = torch.arange(int(s.sum())) - torch.repeat_interleave(starts, s)
    return (crystal * n_max + within).to(device, non_blocking=True)


def refine_cells(A: Tensor, q: Ragged, hkl: Ragged, indexed: Ragged, wavelength: Tensor, params: Params) -> Out:
    device = A.device
    n_c = A.shape[0]
    sizes = list(q.host().sizes)
    n_max = max(sizes, default=0)
    flat = _pad_index(sizes, max(n_max, 1), device)
    n_pad = max(n_max, 1)

    def pad(values: Tensor, fill=0) -> Tensor:
        out = values.new_full((n_c * n_pad, *values.shape[1:]), fill)
        out[flat] = values
        return out.view(n_c, n_pad, *values.shape[1:])

    qp = pad(q.values.to(F64))
    hp = pad(hkl.values.to(F64))
    valid = pad(torch.ones(len(flat), dtype=torch.bool, device=device), False)
    sel = pad(indexed.values.to(torch.bool), False) & valid
    T = torch.tensor(params.dofs, dtype=F64, device=device).T.reshape(6, -1)
    m = 3 + T.shape[1]

    A0 = A.to(F64)
    M, info = torch.linalg.inv_ex(A0.transpose(-1, -2))
    edges = torch.linalg.vector_norm(M, dim=-2)
    av, bv, cv = M.unbind(-1)
    cosines = torch.stack(
        [(bv * cv).sum(-1) / (edges[:, 1] * edges[:, 2]),
         (av * cv).sum(-1) / (edges[:, 0] * edges[:, 2]),
         (av * bv).sum(-1) / (edges[:, 0] * edges[:, 1])],
        -1,
    )
    p0 = torch.cat([edges, cosines.acos()], -1)
    B0, _ = _cell_basis(p0, T)
    B0_inv, info_b = torch.linalg.inv_ex(B0)
    U0 = A0 @ B0_inv
    dead = (info != 0) | (info_b != 0) | ~torch.isfinite(p0).all(-1)

    angle = torch.full_like(edges, params.angle_tolerance)
    prior_width = torch.cat([params.edge_tolerance * edges, angle], -1) / 3.0
    Tw = T / prior_width[:, :, None]
    prior_H = Tw.transpose(-1, -2) @ Tw

    wl = wavelength.to(device, F64)
    has_k = wl > 0
    beam = torch.zeros_like(A0[:, 0])
    beam[:, 2] = torch.where(has_k, 1.0 / wl.clamp_min(1e-30), 0.0)
    k_out = qp + beam[:, None]
    khat = k_out / torch.linalg.vector_norm(k_out, dim=-1, keepdim=True).clamp_min(1e-12)
    khat = torch.where(has_k[:, None, None], khat, 0.0)

    def parts(Am, h, s):
        r = (h @ Am.transpose(-1, -2) - qp) * s[..., None]
        par = (r * khat).sum(-1)
        return (r - par[..., None] * khat).square().sum(-1), par.square()

    perp2, par2 = parts(A0, hp, sel)
    n_sel = sel.sum(-1)
    s_par = (par2.sum(-1) / n_sel).sqrt().clamp_min(1e-9)
    s_perp = (perp2.sum(-1) / n_sel / torch.where(has_k, 2.0, 3.0)).sqrt().clamp_min(1e-9)
    s_perp = torch.where(has_k, torch.maximum(s_perp, s_par / 100.0), s_perp)

    def mean_square(Am, h, s):
        perp2, par2 = parts(Am, h, s)
        total = perp2.sum(-1) / s_perp.square() + par2.sum(-1) / s_par.square()
        return total / (4 * s.sum(-1))

    before = mean_square(A0, hp, sel)
    eye = torch.eye(3, dtype=F64, device=device)
    W = torch.cat(
        [(eye - khat[..., :, None] * khat[..., None, :]) / s_perp[:, None, None, None],
         (khat / s_par[:, None, None])[..., None, :]],
        -2,
    )

    theta = torch.zeros(n_c, m, dtype=F64, device=device)
    A_cur = A0
    for _ in range(params.rounds):
        dead |= n_sel * 3 <= m
        Ws = W * sel[..., None, None]
        A_ref, D = _model(theta, U0, p0, T)
        r = (Ws @ (hp @ A_ref.transpose(-1, -2) - qp)[..., None]).squeeze(-1)
        u = (Ws.transpose(-1, -2) @ r[..., None]).squeeze(-1)
        P = torch.einsum("cnk,cnj->ckj", u, hp).flatten(1)
        Q = torch.einsum("cnkl,cnj,cni->ckjli", Ws.transpose(-1, -2) @ Ws, hp, hp).reshape(n_c, 9, 9)

        def energy(A_x, x):
            # the loss less its part that stays constant within this round
            delta = (A_x - A_ref).flatten(1)
            prior = (Tw @ x[:, 3:, None]).squeeze(-1)
            return 2.0 * (delta * P).sum(-1) + (delta[:, None] @ Q @ delta[..., None]).flatten() + prior.square().sum(-1)

        A_cur, x = A_ref, theta
        loss = energy(A_cur, x)
        lam = torch.full((n_c,), 1e-3, dtype=F64, device=device)
        for _ in range(params.iters):
            delta = (A_cur - A_ref).flatten(1)
            g = (D @ (P + (Q @ delta[..., None]).squeeze(-1))[..., None]).squeeze(-1)
            prior = (Tw @ x[:, 3:, None]).squeeze(-1)
            g[:, 3:] += (Tw.transpose(-1, -2) @ prior[..., None]).squeeze(-1)
            H = D @ Q @ D.transpose(-1, -2)
            H[:, 3:, 3:] += prior_H
            H = H + torch.diag_embed(lam[:, None] * H.diagonal(0, -2, -1) + 1e-18)
            step, info = torch.linalg.solve_ex(H, -g)
            dead |= info != 0
            cand = x + step
            A_c, D_c = _model(cand, U0, p0, T)
            loss_c = energy(A_c, cand)
            ok = (loss_c < loss) & torch.isfinite(cand).all(-1)
            x = torch.where(ok[:, None], cand, x)
            A_cur = torch.where(ok[:, None, None], A_c, A_cur)
            D = torch.where(ok[:, None, None], D_c, D)
            loss = torch.where(ok, loss_c, loss)
            lam = torch.where(ok, lam / 3.0, lam * 10.0)
        theta = x
        dead |= ~torch.isfinite(A_cur).flatten(1).all(-1)
        A_safe = torch.where(dead[:, None, None], eye, A_cur)
        hp = torch.round(qp @ torch.linalg.inv_ex(A_safe)[0].transpose(-1, -2))
        d = hp @ A_safe.transpose(-1, -2) - qp
        sel = (torch.linalg.vector_norm(d, dim=-1) < params.q_tolerance) & valid
        n_sel = sel.sum(-1)

    dead |= n_sel == 0
    improved = mean_square(A_cur, hp, sel) <= before
    sq = (hp @ A_cur.transpose(-1, -2) - qp).square().sum(-1)
    rmsd = ((sq * sel).sum(-1) / n_sel).sqrt()
    hkl_out = torch.nan_to_num(hp).to(torch.int64).reshape(-1, 3)[flat]
    sel_out = sel.reshape(-1)[flat]
    return Out(
        A_cur,
        Ragged(hkl_out, q.offsets, sizes),
        Ragged(sel_out, q.offsets, sizes),
        rmsd,
        improved & ~dead,
        dead,
    )
