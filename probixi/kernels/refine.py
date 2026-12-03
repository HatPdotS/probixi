"""Triton kernel of refine_orientations (probixi/steps/refine_orientations).

One program per candidate runs every Adam step in registers. Each step loops
over the frame's peaks in chunks of BLOCK, so frames of any size are taken.
Nothing per peak is kept between steps: a chunk's hkl and inliers are
recomputed from the matrix of the last assignment, whose adjugate stays in
registers, which gives the same hkl as storing them.
"""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib


@triton.jit
def rotation(x, y, z):
    # Rodrigues R = I + a K + b K^2, a = sin t / t, b = (1 - cos t) / t^2, row-major
    norm2 = x * x + y * y + z * z
    theta = lib.sqrt(tl.maximum(norm2, 1.0e-24))
    sn = lib.sin(theta)
    cs = lib.cos(theta)
    a = sn / theta
    b = (1.0 - cs) / (theta * theta)
    return (
        1.0 - b * (y * y + z * z),
        b * x * y - a * z,
        b * x * z + a * y,
        b * x * y + a * z,
        1.0 - b * (x * x + z * z),
        b * y * z - a * x,
        b * x * z - a * y,
        b * y * z + a * x,
        1.0 - b * (x * x + y * y),
        a,
        b,
        theta,
        sn,
        cs,
        norm2,
    )


@triton.jit
def adjugate(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    # adj(A) and det(A): A^-1 = adj / det
    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12
    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c10 + a02 * c20
    return c00, c01, c02, c10, c11, c12, c20, c21, c22, det


@triton.jit
def assign(
    e00, e01, e02, e10, e11, e12, e20, e21, e22,
    c00, c01, c02, c10, c11, c12, c20, c21, c22, det,
    qx, qy, qz, valid, tol2,
):
    # hkl = round(E^-1 q); a match lies within sqrt(tol2) of E hkl
    h = lib.nearbyint((c00 * qx + c01 * qy + c02 * qz) / det)
    k = lib.nearbyint((c10 * qx + c11 * qy + c12 * qz) / det)
    ell = lib.nearbyint((c20 * qx + c21 * qy + c22 * qz) / det)
    dx = e00 * h + e01 * k + e02 * ell - qx
    dy = e10 * h + e11 * k + e12 * ell - qy
    dz = e20 * h + e21 * k + e22 * ell - qz
    match = (dx * dx + dy * dy + dz * dz < tol2) & valid
    return h, k, ell, match


@triton.jit
def kernel(
    A,  # (C, 9) candidates
    Q,  # (N, 3) peaks of every frame
    W,  # (N,) weights (unused without HAS_W)
    CF,  # (C,) int32 frame of each candidate
    AOFF,  # (F + 1,) int64 candidate offsets
    QOFF,  # (F + 1,) int64 peak offsets
    POFF,  # (F + 1,) int64 (candidate, peak) pair offsets
    BC1,  # (steps,) lr / (1 - 0.9^t)
    BC2,  # (steps,) sqrt(1 - 0.999^t)
    AO,
    HK,
    IDX,
    RMS,
    SCORE,
    NI,
    HIST,  # (C, steps) loss of each candidate per step
    steps,
    reassign,
    min_indexed,
    tol2,  # q_tolerance squared, rounded once, as the reference compares
    HAS_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    f = tl.load(CF + c).to(tl.int64)
    q0 = tl.load(QOFF + f)
    n = (tl.load(QOFF + f + 1) - q0).to(tl.int32)
    # this candidate's run of pairs: the frame's run, then n per earlier candidate
    p0 = tl.load(POFF + f) + (c - tl.load(AOFF + f)) * n
    lane = tl.arange(0, BLOCK)
    b00 = tl.load(A + c * 9)
    b01 = tl.load(A + c * 9 + 1)
    b02 = tl.load(A + c * 9 + 2)
    b10 = tl.load(A + c * 9 + 3)
    b11 = tl.load(A + c * 9 + 4)
    b12 = tl.load(A + c * 9 + 5)
    b20 = tl.load(A + c * 9 + 6)
    b21 = tl.load(A + c * 9 + 7)
    b22 = tl.load(A + c * 9 + 8)
    x = tl.full((), 0.0, tl.float32)
    y = x
    z = x
    mx = x
    my = x
    mz = x
    vx = x
    vy = x
    vz = x
    # the matrix the hkl are assigned from: the anchor, then every `reassign` steps
    e00, e01, e02, e10, e11, e12, e20, e21, e22 = b00, b01, b02, b10, b11, b12, b20, b21, b22
    c00, c01, c02, c10, c11, c12, c20, c21, c22, det = adjugate(
        e00, e01, e02, e10, e11, e12, e20, e21, e22
    )
    for step in range(0, steps):
        r00, r01, r02, r10, r11, r12, r20, r21, r22, a, b, theta, sn, cs, norm2 = (
            rotation(x, y, z)
        )
        a00 = r00 * b00 + r01 * b10 + r02 * b20
        a01 = r00 * b01 + r01 * b11 + r02 * b21
        a02 = r00 * b02 + r01 * b12 + r02 * b22
        a10 = r10 * b00 + r11 * b10 + r12 * b20
        a11 = r10 * b01 + r11 * b11 + r12 * b21
        a12 = r10 * b02 + r11 * b12 + r12 * b22
        a20 = r20 * b00 + r21 * b10 + r22 * b20
        a21 = r20 * b01 + r21 * b11 + r22 * b21
        a22 = r20 * b02 + r21 * b12 + r22 * b22
        if (step > 0) & (step % reassign == 0):
            e00, e01, e02, e10, e11, e12, e20, e21, e22 = a00, a01, a02, a10, a11, a12, a20, a21, a22
            c00, c01, c02, c10, c11, c12, c20, c21, c22, det = adjugate(
                e00, e01, e02, e10, e11, e12, e20, e21, e22
            )
        # per-lane sums over the chunks; the gradient's terms without the 1 / per_w
        s_w = tl.zeros((BLOCK,), tl.float32)
        s_n = tl.zeros((BLOCK,), tl.int32)
        s_l = tl.zeros((BLOCK,), tl.float32)
        s_vx = tl.zeros((BLOCK,), tl.float32)
        s_vy = tl.zeros((BLOCK,), tl.float32)
        s_vz = tl.zeros((BLOCK,), tl.float32)
        s_cx = tl.zeros((BLOCK,), tl.float32)
        s_cy = tl.zeros((BLOCK,), tl.float32)
        s_cz = tl.zeros((BLOCK,), tl.float32)
        s_r1 = tl.zeros((BLOCK,), tl.float32)
        s_r2 = tl.zeros((BLOCK,), tl.float32)
        for start in range(0, n, BLOCK):
            i = start + lane
            valid = i < n
            qx = tl.load(Q + (q0 + i) * 3, valid, 0.0)
            qy = tl.load(Q + (q0 + i) * 3 + 1, valid, 0.0)
            qz = tl.load(Q + (q0 + i) * 3 + 2, valid, 0.0)
            if HAS_W:
                w = tl.load(W + q0 + i, valid, 0.0)
            else:
                w = valid.to(tl.float32)
            h, k, ell, match = assign(
                e00, e01, e02, e10, e11, e12, e20, e21, e22,
                c00, c01, c02, c10, c11, c12, c20, c21, c22, det,
                qx, qy, qz, valid, tol2,
            )
            dx = a00 * h + a01 * k + a02 * ell - qx
            dy = a10 * h + a11 * k + a12 * ell - qy
            dz = a20 * h + a21 * k + a22 * ell - qz
            wm = tl.where(match, w, 0.0)
            s_w += wm
            s_n += match.to(tl.int32)
            s_l += (dx * dx + dy * dy + dz * dz) * wm
            # gradient of R(omega) @ u, with u = A_anchor @ hkl
            ux = b00 * h + b01 * k + b02 * ell
            uy = b10 * h + b11 * k + b12 * ell
            uz = b20 * h + b21 * k + b22 * ell
            cx = y * uz - z * uy
            cy = z * ux - x * uz
            cz = x * uy - y * ux
            ddx = y * cz - z * cy
            ddy = z * cx - x * cz
            ddz = x * cy - y * cx
            gx = 2.0 * wm * dx
            gy = 2.0 * wm * dy
            gz = 2.0 * wm * dz
            go_x = gy * z - gz * y
            go_y = gz * x - gx * z
            go_z = gx * y - gy * x
            s_vx += uy * gz - uz * gy
            s_vy += uz * gx - ux * gz
            s_vz += ux * gy - uy * gx
            s_cx += (cy * gz - cz * gy) + (uy * go_z - uz * go_y)
            s_cy += (cz * gx - cx * gz) + (uz * go_x - ux * go_z)
            s_cz += (cx * gy - cy * gx) + (ux * go_y - uy * go_x)
            s_r1 += cx * gx + cy * gy + cz * gz
            s_r2 += ddx * gx + ddy * gy + ddz * gz
        per_w = tl.maximum(tl.sum(s_w, 0), 1.0)
        count = tl.sum(s_n, 0)
        loss = tl.sum(s_l, 0) / per_w + (count < min_indexed).to(tl.float32)
        tl.store(HIST + c * steps + step, loss)
        adot = (theta * cs - sn) / (theta * theta)
        bdot = (theta * sn - 2.0 * (1.0 - cs)) / (theta * theta * theta)
        # chain rule through theta, with d theta / d omega = omega / theta
        radial = tl.where(
            norm2 > 1.0e-24,
            (adot * tl.sum(s_r1, 0) + bdot * tl.sum(s_r2, 0)) / theta,
            0.0,
        )
        gradx = (a * tl.sum(s_vx, 0) + b * tl.sum(s_cx, 0) + x * radial) / per_w
        grady = (a * tl.sum(s_vy, 0) + b * tl.sum(s_cy, 0) + y * radial) / per_w
        gradz = (a * tl.sum(s_vz, 0) + b * tl.sum(s_cz, 0) + z * radial) / per_w
        # Adam with betas (0.9, 0.999) and eps 1e-8; BC1, BC2 hold the bias corrections
        mx = mx + (gradx - mx) * 0.1
        my = my + (grady - my) * 0.1
        mz = mz + (gradz - mz) * 0.1
        vx = vx * 0.999 + gradx * gradx * 0.001
        vy = vy * 0.999 + grady * grady * 0.001
        vz = vz * 0.999 + gradz * gradz * 0.001
        step_size = tl.load(BC1 + step)
        bias_sqrt = tl.load(BC2 + step)
        x = x - step_size * mx / (lib.sqrt(vx) / bias_sqrt + 1.0e-8)
        y = y - step_size * my / (lib.sqrt(vy) / bias_sqrt + 1.0e-8)
        z = z - step_size * mz / (lib.sqrt(vz) / bias_sqrt + 1.0e-8)
    r00, r01, r02, r10, r11, r12, r20, r21, r22, _, _, _, _, _, _ = rotation(x, y, z)
    a00 = r00 * b00 + r01 * b10 + r02 * b20
    a01 = r00 * b01 + r01 * b11 + r02 * b21
    a02 = r00 * b02 + r01 * b12 + r02 * b22
    a10 = r10 * b00 + r11 * b10 + r12 * b20
    a11 = r10 * b01 + r11 * b11 + r12 * b21
    a12 = r10 * b02 + r11 * b12 + r12 * b22
    a20 = r20 * b00 + r21 * b10 + r22 * b20
    a21 = r20 * b01 + r21 * b11 + r22 * b21
    a22 = r20 * b02 + r21 * b12 + r22 * b22
    c00, c01, c02, c10, c11, c12, c20, c21, c22, det = adjugate(
        a00, a01, a02, a10, a11, a12, a20, a21, a22
    )
    s_n = tl.zeros((BLOCK,), tl.int32)
    s_sq = tl.zeros((BLOCK,), tl.float32)
    s_w = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, n, BLOCK):
        i = start + lane
        valid = i < n
        qx = tl.load(Q + (q0 + i) * 3, valid, 0.0)
        qy = tl.load(Q + (q0 + i) * 3 + 1, valid, 0.0)
        qz = tl.load(Q + (q0 + i) * 3 + 2, valid, 0.0)
        if HAS_W:
            w = tl.load(W + q0 + i, valid, 0.0)
        else:
            w = valid.to(tl.float32)
        h, k, ell, match = assign(
            a00, a01, a02, a10, a11, a12, a20, a21, a22,
            c00, c01, c02, c10, c11, c12, c20, c21, c22, det,
            qx, qy, qz, valid, tol2,
        )
        dx = a00 * h + a01 * k + a02 * ell - qx
        dy = a10 * h + a11 * k + a12 * ell - qy
        dz = a20 * h + a21 * k + a22 * ell - qz
        s_n += match.to(tl.int32)
        s_sq += tl.where(match, dx * dx + dy * dy + dz * dz, 0.0)
        s_w += tl.where(match, w, 0.0)
        out = p0 + i
        tl.store(HK + out * 3, h.to(tl.int64), valid)
        tl.store(HK + out * 3 + 1, k.to(tl.int64), valid)
        tl.store(HK + out * 3 + 2, ell.to(tl.int64), valid)
        tl.store(IDX + out, match, valid)
    count = tl.sum(s_n, 0)
    tl.store(AO + c * 9, a00)
    tl.store(AO + c * 9 + 1, a01)
    tl.store(AO + c * 9 + 2, a02)
    tl.store(AO + c * 9 + 3, a10)
    tl.store(AO + c * 9 + 4, a11)
    tl.store(AO + c * 9 + 5, a12)
    tl.store(AO + c * 9 + 6, a20)
    tl.store(AO + c * 9 + 7, a21)
    tl.store(AO + c * 9 + 8, a22)
    tl.store(RMS + c, lib.sqrt(tl.sum(s_sq, 0) / tl.maximum(count, 1)))
    tl.store(NI + c, count)
    tl.store(SCORE + c, tl.sum(s_w, 0))


@triton.jit
def frame_history(HIST, AOFF, OUT, steps, BLOCK: tl.constexpr):
    # OUT[f, s] = sum of HIST[c, s] over the frame's candidates, in order
    f = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = s < steps
    acc = tl.zeros((BLOCK,), tl.float32)
    for c in range(tl.load(AOFF + f), tl.load(AOFF + f + 1)):
        acc += tl.load(HIST + c * steps + s, live, 0.0)
    tl.store(OUT + f * steps + s, acc, live)


@lru_cache(maxsize=4)
def _bias_corrections(lr, max_iters, device):
    # Adam's bias corrections per step (a constant table of the parameters)
    n = max(max_iters, 1)
    bc1 = torch.tensor([lr / (1 - 0.9 ** (s + 1)) for s in range(n)], dtype=torch.float32)
    bc2 = torch.tensor([math.sqrt(1 - 0.999 ** (s + 1)) for s in range(n)], dtype=torch.float32)
    return bc1.to(device, non_blocking=True), bc2.to(device, non_blocking=True)


def refine_triton(
    A,
    a_offsets,
    q,
    q_offsets,
    weights,
    pair_offsets,
    n_pairs,
    max_peaks,
    *,
    q_tolerance,
    lr,
    max_iters,
    reassign_every,
    min_indexed,
):
    """Refine every candidate of every frame; no host sync.

    A (C, 3, 3), q (N, 3) and weights (N,) or None, float32 on one CUDA
    device; offsets (F + 1,) int64 of the candidates, peaks and (candidate,
    peak) pairs per frame. ``n_pairs`` and ``max_peaks`` are host numbers.
    Returns A (C, 3, 3), rmsd, soft_score (C,), n_indexed (C,) int64,
    indexed (n_pairs,) bool, hkl (n_pairs, 3) int64, history (F, max_iters).
    """
    dev = A.device
    C, F = A.shape[0], a_offsets.numel() - 1
    steps = max(int(max_iters), 0)
    AO = torch.empty((C, 3, 3), device=dev, dtype=torch.float32)
    RMS = torch.empty(C, device=dev, dtype=torch.float32)
    SCORE = torch.empty(C, device=dev, dtype=torch.float32)
    NI = torch.empty(C, device=dev, dtype=torch.int64)
    # at least one row each, so that no pointer the kernel gets is null
    HK = torch.empty((max(n_pairs, 1), 3), device=dev, dtype=torch.int64)[:n_pairs]
    IDX = torch.empty(max(n_pairs, 1), device=dev, dtype=torch.bool)[:n_pairs]
    history = torch.zeros((F, steps), device=dev, dtype=torch.float32)
    if C == 0:
        return AO, RMS, SCORE, NI, IDX, HK, history
    cf = torch.searchsorted(a_offsets[1:], torch.arange(C, device=dev), right=True).to(torch.int32)
    bc1, bc2 = _bias_corrections(float(lr), steps, dev)
    HIST = torch.empty((C, max(steps, 1)), device=dev, dtype=torch.float32)
    block = min(max(triton.next_power_of_2(max(int(max_peaks), 1)), 16), 128)
    if q.shape[0] == 0:
        q = torch.zeros((1, 3), device=dev, dtype=torch.float32)
        weights = None
    kernel[(C,)](
        A.contiguous(),
        q.contiguous(),
        weights.contiguous() if weights is not None else q,
        cf,
        a_offsets,
        q_offsets,
        pair_offsets,
        bc1,
        bc2,
        AO,
        HK,
        IDX,
        RMS,
        SCORE,
        NI,
        HIST,
        steps,
        # never reassigning is reassigning after the last step
        int(reassign_every) if reassign_every > 0 else steps + 1,
        int(min_indexed),
        float(q_tolerance) ** 2,
        HAS_W=weights is not None,
        BLOCK=block,
        num_warps=max(1, min(4, block // 32)),
        enable_fp_fusion=False,
    )
    if steps:
        frame_history[(F, triton.cdiv(steps, 128))](HIST, a_offsets, history, steps, BLOCK=128)
    return AO, RMS, SCORE, NI, IDX, HK, history
