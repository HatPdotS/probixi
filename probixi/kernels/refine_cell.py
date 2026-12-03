import itertools
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib

from probixi.indexer.refine import CELL_ROUNDS, _cell_dofs

# One program per crystal runs every Levenberg-Marquardt round, its steps and the
# hkl reassignment between rounds in float64. A 3x3 matrix is held as a 16-vector
# c = 3 k + j (9 used); the parameters x are the rotation's axis-angle and then
# the template's free cell parameters, padded to 16.
CHUNK = 16


@triton.jit
def of3(i, v0, v1, v2):
    # v[i] at each position of the index block i (0..2)
    return tl.where(i == 0, v0, tl.where(i == 1, v1, v2))


@triton.jit
def pick(r, c, m00, m01, m02, m10, m11, m12, m20, m21, m22):
    # m[r, c] at each position of the index blocks r, c (0..2)
    return of3(r, of3(c, m00, m01, m02), of3(c, m10, m11, m12), of3(c, m20, m21, m22))


@triton.jit
def finite(v):
    return (v - v) == 0.0


@triton.jit
def mm(a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b01, b02, b10, b11, b12, b20, b21, b22):
    return (
        a00 * b00 + a01 * b10 + a02 * b20,
        a00 * b01 + a01 * b11 + a02 * b21,
        a00 * b02 + a01 * b12 + a02 * b22,
        a10 * b00 + a11 * b10 + a12 * b20,
        a10 * b01 + a11 * b11 + a12 * b21,
        a10 * b02 + a11 * b12 + a12 * b22,
        a20 * b00 + a21 * b10 + a22 * b20,
        a20 * b01 + a21 * b11 + a22 * b21,
        a20 * b02 + a21 * b12 + a22 * b22,
    )


@triton.jit
def inv3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    # adjugate over determinant, and the determinant (0: singular, the inverse inf or nan)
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
    return (
        c00 / det,
        c01 / det,
        c02 / det,
        c10 / det,
        c11 / det,
        c12 / det,
        c20 / det,
        c21 / det,
        c22 / det,
        det,
    )


@triton.jit
def rotation(x, y, z):
    # Rodrigues R = I + a K + b K^2 and the left Jacobian J = I + b K + c K^2, row-major
    t2 = tl.maximum(x * x + y * y + z * z, 1.0e-24)
    t = lib.sqrt(t2)
    half = lib.sin(0.5 * t)
    a = lib.sin(t) / t
    b = 2.0 * half * half / t2
    c = tl.where(
        t < 0.3,
        1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0,
        (t - lib.sin(t)) / (t2 * t),
    )
    k00 = -(y * y + z * z)
    k11 = -(x * x + z * z)
    k22 = -(x * x + y * y)
    xy = x * y
    xz = x * z
    yz = y * z
    return (
        1.0 + b * k00,
        -a * z + b * xy,
        a * y + b * xz,
        a * z + b * xy,
        1.0 + b * k11,
        -a * x + b * yz,
        -a * y + b * xz,
        a * x + b * yz,
        1.0 + b * k22,
        1.0 + c * k00,
        -b * z + c * xy,
        b * y + c * xz,
        b * z + c * xy,
        1.0 + c * k11,
        -b * x + c * yz,
        -b * y + c * xz,
        b * x + c * yz,
        1.0 + c * k22,
    )


@triton.jit
def basis(a, b, c, al, be, ga):
    # Lower triangular B = M^-T of the cell, M upper triangular, and the nonzero
    # entries of dM / dp per cell parameter p (as (0,0); (0,1) (1,1); (0,2) (1,2) (2,2))
    ca = lib.cos(al)
    cb = lib.cos(be)
    cg = lib.cos(ga)
    sa = lib.sin(al)
    sb = lib.sin(be)
    sg = lib.sin(ga)
    qy = (ca - cb * cg) / sg
    cx = c * cb
    cy = c * qy
    cz2 = c * c - cx * cx - cy * cy
    live = cz2 >= 1.0e-12
    cz = tl.where(live, lib.sqrt(tl.maximum(cz2, 1.0e-12)), 1.0e-6)
    dcy_al = -c * sa / sg
    dcy_be = c * sb * cg / sg
    dcy_ga = c * (cb - ca * cg) / (sg * sg)
    dcx_be = -c * sb
    d0 = tl.where(live, (c - cx * cb - cy * qy) / cz, 0.0)
    d1 = tl.where(live, -cy * dcy_al / cz, 0.0)
    d2 = tl.where(live, -(cx * dcx_be + cy * dcy_be) / cz, 0.0)
    d3 = tl.where(live, -cy * dcy_ga / cz, 0.0)
    return (
        1.0 / a,
        -cg / (a * sg),
        1.0 / (b * sg),
        (cg * cy - cx * sg) / (a * sg * cz),
        -cy / (b * sg * cz),
        1.0 / cz,
        cg,
        sg,
        cb,
        qy,
        d0,
        dcy_al,
        d1,
        dcx_be,
        dcy_be,
        d2,
        -b * sg,
        b * cg,
        dcy_ga,
        d3,
    )


@triton.jit
def cell_row(k, j, a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b10, b11, b20, b21, b22, l00, l10, l11, l20, l21, l22):
    # A L B at (k, j), with L and B lower triangular
    y00 = l00 * b00
    y10 = l10 * b00 + l11 * b10
    y11 = l11 * b11
    y20 = l20 * b00 + l21 * b10 + l22 * b20
    y21 = l21 * b11 + l22 * b21
    y22 = l22 * b22
    return pick(
        k,
        j,
        a00 * y00 + a01 * y10 + a02 * y20,
        a01 * y11 + a02 * y21,
        a02 * y22,
        a10 * y00 + a11 * y10 + a12 * y20,
        a11 * y11 + a12 * y21,
        a12 * y22,
        a20 * y00 + a21 * y10 + a22 * y20,
        a21 * y11 + a22 * y21,
        a22 * y22,
    )


@triton.jit
def model(x, pv, pr, kk, jj, TP, u00, u01, u02, u10, u11, u12, u20, u21, u22, p0a, p0b, p0c, p0al, p0be, p0ga):
    # A = R(x_rot) U0 B(p0 + T x_cell) and D[p, (k, j)] = dA[k, j] / dx_p
    r00, r01, r02, r10, r11, r12, r20, r21, r22, j00, j01, j02, j10, j11, j12, j20, j21, j22 = rotation(
        tl.sum(tl.where(pv == 0, x, 0.0), 0),
        tl.sum(tl.where(pv == 1, x, 0.0), 0),
        tl.sum(tl.where(pv == 2, x, 0.0), 0),
    )
    # TP[p, t] = T[t, p - 3]
    pa = p0a + tl.sum(tl.load(TP + pv * 8) * x, 0)
    pb = p0b + tl.sum(tl.load(TP + pv * 8 + 1) * x, 0)
    pc = p0c + tl.sum(tl.load(TP + pv * 8 + 2) * x, 0)
    pal = p0al + tl.sum(tl.load(TP + pv * 8 + 3) * x, 0)
    pbe = p0be + tl.sum(tl.load(TP + pv * 8 + 4) * x, 0)
    pga = p0ga + tl.sum(tl.load(TP + pv * 8 + 5) * x, 0)
    (b00, b10, b11, b20, b21, b22, cg, sg, cb, qy, d0, dcy_al, d1, dcx_be, dcy_be, d2, mbsg, bcg, dcy_ga, d3) = basis(
        pa, pb, pc, pal, pbe, pga
    )
    v00, v01, v02, v10, v11, v12, v20, v21, v22 = mm(
        u00, u01, u02, u10, u11, u12, u20, u21, u22, b00, 0.0, 0.0, b10, b11, 0.0, b20, b21, b22
    )
    a00, a01, a02, a10, a11, a12, a20, a21, a22 = mm(
        r00, r01, r02, r10, r11, r12, r20, r21, r22, v00, v01, v02, v10, v11, v12, v20, v21, v22
    )
    # rotation rows: D_p = [J e_p]x A, so column j is (J e_p) x A[:, j]
    k1 = (kk + 1) % 3
    k2 = (kk + 2) % 3
    rot = pick(k1, pr, j00, j01, j02, j10, j11, j12, j20, j21, j22) * pick(
        k2, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22
    ) - pick(k2, pr, j00, j01, j02, j10, j11, j12, j20, j21, j22) * pick(
        k1, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22
    )
    D = tl.where(pr < 3, rot, 0.0)
    # cell rows: D_p = A G B, G = -sum_t T[t, p - 3] dM_t^T
    D -= tl.load(TP + pr * 8) * cell_row(
        kk, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b10, b11, b20, b21, b22, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    D -= tl.load(TP + pr * 8 + 1) * cell_row(
        kk, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b10, b11, b20, b21, b22, 0.0, cg, sg, 0.0, 0.0, 0.0
    )
    D -= tl.load(TP + pr * 8 + 2) * cell_row(
        kk, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b10, b11, b20, b21, b22, 0.0, 0.0, 0.0, cb, qy, d0
    )
    D -= tl.load(TP + pr * 8 + 3) * cell_row(
        kk, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b10, b11, b20, b21, b22, 0.0, 0.0, 0.0, 0.0, dcy_al, d1
    )
    D -= tl.load(TP + pr * 8 + 4) * cell_row(
        kk, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b10, b11, b20, b21, b22, 0.0, 0.0, 0.0, dcx_be, dcy_be, d2
    )
    D -= tl.load(TP + pr * 8 + 5) * cell_row(
        kk, jj, a00, a01, a02, a10, a11, a12, a20, a21, a22, b00, b10, b11, b20, b21, b22, 0.0, mbsg, bcg, 0.0, dcy_ga, d3
    )
    return a00, a01, a02, a10, a11, a12, a20, a21, a22, tl.where(kk < 3, D, 0.0)


@triton.jit
def solve(H, rhs, dead, pr, pc, pv, M: tl.constexpr):
    # Gauss-Jordan on the leading M x M block, which the damping keeps positive definite
    for t in tl.static_range(M):
        piv = tl.sum(tl.sum(tl.where((pr == t) & (pc == t), H, 0.0), 1), 0)
        dead = dead | (piv == 0.0)
        row = tl.sum(tl.where(pr == t, H, 0.0), 0) / piv
        col = tl.sum(tl.where(pc == t, H, 0.0), 1)
        bt = tl.sum(tl.where(pv == t, rhs, 0.0), 0) / piv
        H = tl.where(pr == t, row[None, :], H - col[:, None] * row[None, :])
        rhs = tl.where(pv == t, bt, rhs - col * bt)
    return rhs, dead


@triton.jit
def peaks(Q, HKL, SEL, row, valid):
    qx = tl.load(Q + row * 3, valid, 0.0).to(tl.float64)
    qy = tl.load(Q + row * 3 + 1, valid, 0.0).to(tl.float64)
    qz = tl.load(Q + row * 3 + 2, valid, 0.0).to(tl.float64)
    h = tl.load(HKL + row * 3, valid, 0).to(tl.float64)
    k = tl.load(HKL + row * 3 + 1, valid, 0).to(tl.float64)
    ell = tl.load(HKL + row * 3 + 2, valid, 0).to(tl.float64)
    s = tl.load(SEL + row, valid, False) & valid
    return qx, qy, qz, h, k, ell, s


@triton.jit
def khat(qx, qy, qz, bz, has_k):
    # unit scattered-beam direction of q + s0 / lambda; zero without a wavelength
    kz = qz + bz
    norm = tl.maximum(lib.sqrt(qx * qx + qy * qy + kz * kz), 1.0e-12)
    return (
        tl.where(has_k, qx / norm, 0.0),
        tl.where(has_k, qy / norm, 0.0),
        tl.where(has_k, kz / norm, 0.0),
    )


@triton.jit
def stats(Q, HKL, SEL, off, n, bz, has_k, a00, a01, a02, a10, a11, a12, a20, a21, a22, CHUNK: tl.constexpr):
    # over the selected peaks: squared residuals across and along the beam, in total, and their count
    i = tl.arange(0, CHUNK)
    perp = tl.zeros([CHUNK], tl.float64)
    par = tl.zeros([CHUNK], tl.float64)
    total = tl.zeros([CHUNK], tl.float64)
    count = tl.zeros([CHUNK], tl.int32)
    for i0 in range(0, n, CHUNK):
        valid = i0 + i < n
        qx, qy, qz, h, k, ell, s = peaks(Q, HKL, SEL, off + i0 + i, valid)
        kx, ky, kz = khat(qx, qy, qz, bz, has_k)
        w = tl.where(s, 1.0, 0.0)
        rx = (a00 * h + a01 * k + a02 * ell - qx) * w
        ry = (a10 * h + a11 * k + a12 * ell - qy) * w
        rz = (a20 * h + a21 * k + a22 * ell - qz) * w
        along = rx * kx + ry * ky + rz * kz
        ex = rx - along * kx
        ey = ry - along * ky
        ez = rz - along * kz
        perp += ex * ex + ey * ey + ez * ez
        par += along * along
        total += rx * rx + ry * ry + rz * rz
        count += s.to(tl.int32)
    return tl.sum(perp, 0), tl.sum(par, 0), tl.sum(total, 0), tl.sum(count, 0)


@triton.jit
def normal(Q, HKL, SEL, off, n, bz, has_k, a00, a01, a02, a10, a11, a12, a20, a21, a22, w_perp, w_par, CHUNK: tl.constexpr):
    # The round's loss is quadratic in A: const + 2 P.dA + dA.Q dA with dA = A - A_ref.
    # Per peak the whitening W^T W = w_perp I + w_par k k^T, so
    # P[(k, j)] = sum (W^T W d)_k h_j and Q[(k, j), (l, i)] = sum (W^T W)_kl h_j h_i
    i = tl.arange(0, CHUNK)
    c = tl.arange(0, 16)
    kc = (c // 3)[None, :]
    jc = (c % 3)[None, :]
    live = (c < 9)[None, :]
    P = tl.zeros([CHUNK, 16], tl.float64)
    S1 = tl.zeros([16, 16], tl.float64)
    S2 = tl.zeros([16, 16], tl.float64)
    for i0 in range(0, n, CHUNK):
        valid = i0 + i < n
        qx, qy, qz, h, k, ell, s = peaks(Q, HKL, SEL, off + i0 + i, valid)
        kx, ky, kz = khat(qx, qy, qz, bz, has_k)
        w = tl.where(s, 1.0, 0.0)[:, None]
        dx = a00 * h + a01 * k + a02 * ell - qx
        dy = a10 * h + a11 * k + a12 * ell - qy
        dz = a20 * h + a21 * k + a22 * ell - qz
        along = kx * dx + ky * dy + kz * dz
        hc = tl.where(live, of3(jc, h[:, None], k[:, None], ell[:, None]), 0.0)
        kh = of3(kc, kx[:, None], ky[:, None], kz[:, None]) * hc
        u = of3(
            kc,
            (w_perp * dx + w_par * kx * along)[:, None],
            (w_perp * dy + w_par * ky * along)[:, None],
            (w_perp * dz + w_par * kz * along)[:, None],
        )
        P += w * u * hc
        S1 += tl.sum((w * hc)[:, :, None] * hc[:, None, :], 0)
        S2 += tl.sum((w * kh)[:, :, None] * kh[:, None, :], 0)
    same = (c // 3)[:, None] == (c // 3)[None, :]
    return tl.sum(P, 0), w_perp * tl.where(same, S1, 0.0) + w_par * S2


@triton.jit
def assign(Q, HKL, SEL, off, n, a00, a01, a02, a10, a11, a12, a20, a21, a22, tol, CHUNK: tl.constexpr):
    # hkl = round(A^-1 q) and the peaks within tol of A hkl, written back; returns their count
    i00, i01, i02, i10, i11, i12, i20, i21, i22, _ = inv3(a00, a01, a02, a10, a11, a12, a20, a21, a22)
    i = tl.arange(0, CHUNK)
    count = tl.zeros([CHUNK], tl.int32)
    for i0 in range(0, n, CHUNK):
        valid = i0 + i < n
        row = off + i0 + i
        qx = tl.load(Q + row * 3, valid, 0.0).to(tl.float64)
        qy = tl.load(Q + row * 3 + 1, valid, 0.0).to(tl.float64)
        qz = tl.load(Q + row * 3 + 2, valid, 0.0).to(tl.float64)
        h = lib.nearbyint(i00 * qx + i01 * qy + i02 * qz)
        k = lib.nearbyint(i10 * qx + i11 * qy + i12 * qz)
        ell = lib.nearbyint(i20 * qx + i21 * qy + i22 * qz)
        dx = a00 * h + a01 * k + a02 * ell - qx
        dy = a10 * h + a11 * k + a12 * ell - qy
        dz = a20 * h + a21 * k + a22 * ell - qz
        s = (lib.sqrt(dx * dx + dy * dy + dz * dz) < tol) & valid
        tl.store(HKL + row * 3, tl.where(finite(h), h, 0.0).to(tl.int64), valid)
        tl.store(HKL + row * 3 + 1, tl.where(finite(k), k, 0.0).to(tl.int64), valid)
        tl.store(HKL + row * 3 + 2, tl.where(finite(ell), ell, 0.0).to(tl.int64), valid)
        tl.store(SEL + row, s, valid)
        count += s.to(tl.int32)
    return tl.sum(count, 0)


@triton.jit
def kernel(
    A0,
    Q,
    HKL,
    SEL,
    SPAN,
    WL,
    TP,
    AO,
    OUT,
    TOL,
    EDGE_TOL,
    ANGLE_TOL,
    M: tl.constexpr,
    ROUNDS: tl.constexpr,
    ITERS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # one program per crystal; its peaks are rows SPAN[c, 0] + (0 .. SPAN[c, 1]) of Q, HKL, SEL
    cr = tl.program_id(0)
    off = tl.load(SPAN + cr * 2)
    n = tl.load(SPAN + cr * 2 + 1)
    wl = tl.load(WL + cr)
    has_k = wl > 0.0
    bz = tl.where(has_k, 1.0 / tl.maximum(wl, 1.0e-30), 0.0)
    pv = tl.arange(0, 16)
    pr = pv[:, None]
    pc = pv[None, :]
    kk = pc // 3
    jj = pc % 3
    kv = pv // 3
    jv = pv % 3
    a00 = tl.load(A0 + cr * 9)
    a01 = tl.load(A0 + cr * 9 + 1)
    a02 = tl.load(A0 + cr * 9 + 2)
    a10 = tl.load(A0 + cr * 9 + 3)
    a11 = tl.load(A0 + cr * 9 + 4)
    a12 = tl.load(A0 + cr * 9 + 5)
    a20 = tl.load(A0 + cr * 9 + 6)
    a21 = tl.load(A0 + cr * 9 + 7)
    a22 = tl.load(A0 + cr * 9 + 8)

    # the cell of A0: its real-space axes are the rows of A0^-1
    i00, i01, i02, i10, i11, i12, i20, i21, i22, det = inv3(a00, a01, a02, a10, a11, a12, a20, a21, a22)
    ea = lib.sqrt(i00 * i00 + i01 * i01 + i02 * i02)
    eb = lib.sqrt(i10 * i10 + i11 * i11 + i12 * i12)
    ec = lib.sqrt(i20 * i20 + i21 * i21 + i22 * i22)
    p0al = lib.acos((i10 * i20 + i11 * i21 + i12 * i22) / (eb * ec))
    p0be = lib.acos((i00 * i20 + i01 * i21 + i02 * i22) / (ea * ec))
    p0ga = lib.acos((i00 * i10 + i01 * i11 + i02 * i12) / (ea * eb))
    b00, b10, b11, b20, b21, b22, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = basis(ea, eb, ec, p0al, p0be, p0ga)
    n00, n01, n02, n10, n11, n12, n20, n21, n22, det_b = inv3(b00, 0.0, 0.0, b10, b11, 0.0, b20, b21, b22)
    u00, u01, u02, u10, u11, u12, u20, u21, u22 = mm(
        a00, a01, a02, a10, a11, a12, a20, a21, a22, n00, n01, n02, n10, n11, n12, n20, n21, n22
    )
    dead = (det == 0.0) | (det_b == 0.0)
    dead = dead | ~(finite(ea) & finite(eb) & finite(ec) & finite(p0al) & finite(p0be) & finite(p0ga))

    # prior on the free cell parameters: sigma a third of the cell-match window
    wa = EDGE_TOL * ea / 3.0
    wb = EDGE_TOL * eb / 3.0
    wc = EDGE_TOL * ec / 3.0
    wang = ANGLE_TOL / 3.0
    PH = tl.load(TP + pr * 8) * tl.load(TP + pc * 8) / (wa * wa)
    PH += tl.load(TP + pr * 8 + 1) * tl.load(TP + pc * 8 + 1) / (wb * wb)
    PH += tl.load(TP + pr * 8 + 2) * tl.load(TP + pc * 8 + 2) / (wc * wc)
    PH += tl.load(TP + pr * 8 + 3) * tl.load(TP + pc * 8 + 3) / (wang * wang)
    PH += tl.load(TP + pr * 8 + 4) * tl.load(TP + pc * 8 + 4) / (wang * wang)
    PH += tl.load(TP + pr * 8 + 5) * tl.load(TP + pc * 8 + 5) / (wang * wang)

    # residuals across and along the beam are whitened by their initial RMS
    perp, par, _, ns = stats(Q, HKL, SEL, off, n, bz, has_k, a00, a01, a02, a10, a11, a12, a20, a21, a22, CHUNK)
    s_par = tl.maximum(lib.sqrt(par / ns), 1.0e-9)
    s_perp = tl.maximum(lib.sqrt(perp / ns / tl.where(has_k, 2.0, 3.0)), 1.0e-9)
    s_perp = tl.where(has_k, tl.maximum(s_perp, s_par / 100.0), s_perp)
    before = (perp / (s_perp * s_perp) + par / (s_par * s_par)) / (4.0 * ns)
    w_perp = 1.0 / (s_perp * s_perp)
    w_par = 1.0 / (s_par * s_par) - w_perp

    x = tl.zeros([16], tl.float64)
    c00, c01, c02, c10, c11, c12, c20, c21, c22 = a00, a01, a02, a10, a11, a12, a20, a21, a22
    for rnd in range(ROUNDS):
        dead = dead | (ns * 3 <= M)
        f00, f01, f02, f10, f11, f12, f20, f21, f22, D = model(
            x, pv, pr, kk, jj, TP, u00, u01, u02, u10, u11, u12, u20, u21, u22, ea, eb, ec, p0al, p0be, p0ga
        )
        ref = tl.where(pv < 9, pick(kv, jv, f00, f01, f02, f10, f11, f12, f20, f21, f22), 0.0)
        P, QQ = normal(
            Q, HKL, SEL, off, n, bz, has_k, f00, f01, f02, f10, f11, f12, f20, f21, f22, w_perp, w_par, CHUNK
        )
        c00, c01, c02, c10, c11, c12, c20, c21, c22 = f00, f01, f02, f10, f11, f12, f20, f21, f22
        loss = tl.sum(x * tl.sum(PH * x[None, :], 1), 0)
        lam = w_perp * 0.0 + 1.0e-3
        for it in range(ITERS):
            delta = tl.where(pv < 9, pick(kv, jv, c00, c01, c02, c10, c11, c12, c20, c21, c22), 0.0) - ref
            g = tl.sum(D * (P + tl.sum(QQ * delta[None, :], 1))[None, :], 1) + tl.sum(PH * x[None, :], 1)
            DQ = tl.sum(D[:, :, None] * QQ[None, :, :], 1)
            H = tl.sum(DQ[:, None, :] * D[None, :, :], 2) + PH
            H = tl.where(
                pr == pc,
                tl.where(pr < M, H + (lam * H + 1.0e-18), 1.0),
                tl.where((pr < M) & (pc < M), H, 0.0),
            )
            step, dead = solve(H, -g, dead, pr, pc, pv, M)
            cand = x + step
            e00, e01, e02, e10, e11, e12, e20, e21, e22, Dc = model(
                cand, pv, pr, kk, jj, TP, u00, u01, u02, u10, u11, u12, u20, u21, u22, ea, eb, ec, p0al, p0be, p0ga
            )
            dc = tl.where(pv < 9, pick(kv, jv, e00, e01, e02, e10, e11, e12, e20, e21, e22), 0.0) - ref
            loss_c = (
                2.0 * tl.sum(dc * P, 0)
                + tl.sum(dc * tl.sum(QQ * dc[None, :], 1), 0)
                + tl.sum(cand * tl.sum(PH * cand[None, :], 1), 0)
            )
            ok = (loss_c < loss) & (tl.sum(tl.where((pv < M) & ~finite(cand), 1, 0), 0) == 0)
            x = tl.where(ok, cand, x)
            c00 = tl.where(ok, e00, c00)
            c01 = tl.where(ok, e01, c01)
            c02 = tl.where(ok, e02, c02)
            c10 = tl.where(ok, e10, c10)
            c11 = tl.where(ok, e11, c11)
            c12 = tl.where(ok, e12, c12)
            c20 = tl.where(ok, e20, c20)
            c21 = tl.where(ok, e21, c21)
            c22 = tl.where(ok, e22, c22)
            D = tl.where(ok, Dc, D)
            loss = tl.where(ok, loss_c, loss)
            lam = tl.where(ok, lam / 3.0, lam * 10.0)
        dead = dead | ~(
            finite(c00) & finite(c01) & finite(c02) & finite(c10) & finite(c11) & finite(c12)
            & finite(c20) & finite(c21) & finite(c22)
        )
        ns = assign(
            Q,
            HKL,
            SEL,
            off,
            n,
            tl.where(dead, 1.0, c00),
            tl.where(dead, 0.0, c01),
            tl.where(dead, 0.0, c02),
            tl.where(dead, 0.0, c10),
            tl.where(dead, 1.0, c11),
            tl.where(dead, 0.0, c12),
            tl.where(dead, 0.0, c20),
            tl.where(dead, 0.0, c21),
            tl.where(dead, 1.0, c22),
            TOL,
            CHUNK,
        )
        tl.debug_barrier()

    perp, par, total, ns = stats(Q, HKL, SEL, off, n, bz, has_k, c00, c01, c02, c10, c11, c12, c20, c21, c22, CHUNK)
    dead = dead | (ns == 0)
    improved = (perp / (s_perp * s_perp) + par / (s_par * s_par)) / (4.0 * ns) <= before
    tl.store(AO + cr * 9, c00)
    tl.store(AO + cr * 9 + 1, c01)
    tl.store(AO + cr * 9 + 2, c02)
    tl.store(AO + cr * 9 + 3, c10)
    tl.store(AO + cr * 9 + 4, c11)
    tl.store(AO + cr * 9 + 5, c12)
    tl.store(AO + cr * 9 + 6, c20)
    tl.store(AO + cr * 9 + 7, c21)
    tl.store(AO + cr * 9 + 8, c22)
    tl.store(OUT + cr * 3, lib.sqrt(total / ns))
    tl.store(OUT + cr * 3 + 1, tl.where(improved, 1.0, 0.0))
    tl.store(OUT + cr * 3 + 2, tl.where(dead, 1.0, 0.0))


@lru_cache(None)
def _dofs(cols, device):
    # TP[3 + l, t] = T[t, l], the template's free parameters over the cell's six
    TP = torch.zeros(16, 8, dtype=torch.float64)
    for l, col in enumerate(cols):
        TP[3 + l, :6] = torch.tensor(col, dtype=torch.float64)
    return TP.to(device), 3 + len(cols)


def _to(values, dtype, device):
    # small host lists to the device without a stream sync
    return torch.tensor(values, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def refine_batch(
    A,
    q,
    hkl,
    indexed,
    template,
    q_tolerance,
    iters=8,
    edge_tolerance=0.05,
    angle_tolerance_rad=math.radians(3.0),
    wavelength=None,
):
    out_dtype, device = A[0].dtype, A[0].device
    n_c = len(A)
    sizes = [len(t) for t in q]
    if wavelength is None or isinstance(wavelength, (int, float)):
        wavelength = [wavelength] * n_c
    T = _cell_dofs(template, torch.float64, torch.device("cpu"))[0]
    TP, m = _dofs(tuple(map(tuple, T.T.tolist())), device)
    span = _to([[o, s] for o, s in zip(itertools.accumulate([0, *sizes[:-1]]), sizes)], torch.int64, device)
    wl = _to([w if w is not None and w > 0 else 0.0 for w in wavelength], torch.float64, device)
    A0 = torch.stack(list(A)).to(torch.float64)
    qs = torch.cat(list(q)).contiguous()
    # the kernel reassigns hkl and the selection in place, on these copies
    hk = torch.cat(list(hkl)).to(torch.int64)
    sel = torch.cat(list(indexed))
    AO = torch.empty(n_c, 9, dtype=torch.float64, device=device)
    OUT = torch.empty(n_c, 3, dtype=torch.float64, device=device)
    kernel[(n_c,)](
        A0,
        qs,
        hk,
        sel,
        span,
        wl,
        TP,
        AO,
        OUT,
        float(q_tolerance),
        float(edge_tolerance),
        float(angle_tolerance_rad),
        M=m,
        ROUNDS=CELL_ROUNDS,
        ITERS=iters,
        CHUNK=CHUNK,
    )
    rmsd, improved, dead = OUT.T.tolist()
    A_out = AO.view(n_c, 3, 3).to(out_dtype)
    starts = itertools.accumulate([0, *sizes[:-1]])
    return [
        None if dead[c] else (A_out[c], hk[o : o + s], sel[o : o + s], rmsd[c], bool(improved[c]))
        for c, (o, s) in enumerate(zip(starts, sizes))
    ]
