"""cell_check on CUDA (probixi/steps/cell_check): one crystal per lane.

The arithmetic follows the Rust kernel (native/src/steps/cell_check.rs)
operation by operation: the inverses, norms and dot products in the dtype of A
(float32 or float64), the cell and cell_to_B in float64, with IEEE division and
square root and no fused multiply-adds, so the two kernels round alike. Every
size runs: one program per BLOCK crystals, int64 offsets, no host sync.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib

BLOCK = 128


@triton.jit
def _inv3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    # adjugate over determinant, row-major, and the determinant (0: singular)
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
        lib.div_rn(c00, det),
        lib.div_rn(c01, det),
        lib.div_rn(c02, det),
        lib.div_rn(c10, det),
        lib.div_rn(c11, det),
        lib.div_rn(c12, det),
        lib.div_rn(c20, det),
        lib.div_rn(c21, det),
        lib.div_rn(c22, det),
        det,
    )


@triton.jit
def _sort3(x, y, z):
    lo = tl.minimum(x, y)
    mid = tl.maximum(x, y)
    hi = tl.maximum(mid, z)
    mid = tl.minimum(mid, z)
    return tl.minimum(lo, mid), tl.maximum(lo, mid), hi


@triton.jit
def _clamp1(x):
    # clamp to [-1, 1], keeping nan
    return tl.where(x > 1.0, 1.0, tl.where(x < -1.0, -1.0, x))


@triton.jit(do_not_specialize=["N"])
def cell_check_kernel(A, K, CELL, B, U, VALID, MATCH, N, BLOCK: tl.constexpr):
    # K (8,) float64 = [sorted target edges (3), sorted target angles (3),
    # edge_tolerance, angle_tolerance]
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = i < N
    T = A.dtype.element_ty
    zero = tl.zeros([BLOCK], T)
    one = zero + 1.0
    pa = A + i * 9
    a00 = tl.load(pa, live, 0.0)
    a01 = tl.load(pa + 1, live, 0.0)
    a02 = tl.load(pa + 2, live, 0.0)
    a10 = tl.load(pa + 3, live, 0.0)
    a11 = tl.load(pa + 4, live, 0.0)
    a12 = tl.load(pa + 5, live, 0.0)
    a20 = tl.load(pa + 6, live, 0.0)
    a21 = tl.load(pa + 7, live, 0.0)
    a22 = tl.load(pa + 8, live, 0.0)

    # B_to_cell: the direct axes are the rows of A^-1 (the columns of (A^T)^-1)
    n00, n01, n02, n10, n11, n12, n20, n21, n22, det = _inv3(a00, a01, a02, a10, a11, a12, a20, a21, a22)
    a = lib.sqrt_rn(n00 * n00 + n01 * n01 + n02 * n02).to(tl.float64)
    b = lib.sqrt_rn(n10 * n10 + n11 * n11 + n12 * n12).to(tl.float64)
    c = lib.sqrt_rn(n20 * n20 + n21 * n21 + n22 * n22).to(tl.float64)
    bc = (n10 * n20 + n11 * n21 + n12 * n22).to(tl.float64)
    ac = (n00 * n20 + n01 * n21 + n02 * n22).to(tl.float64)
    ab = (n00 * n10 + n01 * n11 + n02 * n12).to(tl.float64)
    cos_al = lib.div_rn(bc, b * c)
    cos_be = lib.div_rn(ac, a * c)
    cos_ga = lib.div_rn(ab, a * b)
    # |nan| <= 1 and |inf| <= 1 are false: finite and in range
    ok = (det != 0.0) & (tl.abs(cos_al) <= 1.0) & (tl.abs(cos_be) <= 1.0) & (tl.abs(cos_ga) <= 1.0)
    al = lib.acos(_clamp1(cos_al))
    be = lib.acos(_clamp1(cos_be))
    ga = lib.acos(_clamp1(cos_ga))

    # cell_to_B in float64: a along x, b in the xy plane
    ca = lib.cos(al)
    cb = lib.cos(be)
    cg = lib.cos(ga)
    sg = lib.sin(ga)
    ok = ok & (tl.abs(sg) >= tl.full([BLOCK], 1e-12, tl.float64))
    sgs = tl.where(ok, sg, 1.0)
    cx = c * cb
    cy = lib.div_rn(c * (ca - cb * cg), sgs)
    cz2 = c * c - cx * cx - cy * cy
    ok = ok & (cz2 > 0.0)
    cz = lib.sqrt_rn(tl.where(cz2 > 0.0, cz2, 0.0))
    m00 = tl.where(ok, a.to(T), one)
    m01 = tl.where(ok, (b * cg).to(T), zero)
    m02 = tl.where(ok, cx.to(T), zero)
    m11 = tl.where(ok, (b * sg).to(T), one)
    m12 = tl.where(ok, cy.to(T), zero)
    m22 = tl.where(ok, cz.to(T), one)

    # B = Mc^-T and U = A B^-1, in A's dtype
    q00, q01, q02, q10, q11, q12, q20, q21, q22, det_m = _inv3(m00, m01, m02, zero, m11, m12, zero, zero, m22)
    r00, r01, r02, r10, r11, r12, r20, r21, r22, det_b = _inv3(q00, q10, q20, q01, q11, q21, q02, q12, q22)
    ok = ok & (det_m != 0.0) & (det_b != 0.0)

    # the match: sorted edges and angles against the target's
    e0, e1, e2 = _sort3(a, b, c)
    g0, g1, g2 = _sort3(al, be, ga)
    t0 = tl.load(K)
    t1 = tl.load(K + 1)
    t2 = tl.load(K + 2)
    edge_tol = tl.load(K + 6)
    angle_tol = tl.load(K + 7)
    match = ok & (lib.div_rn(tl.abs(e0 - t0), t0) <= edge_tol)
    match = match & (lib.div_rn(tl.abs(e1 - t1), t1) <= edge_tol)
    match = match & (lib.div_rn(tl.abs(e2 - t2), t2) <= edge_tol)
    match = match & (tl.abs(g0 - tl.load(K + 3)) <= angle_tol)
    match = match & (tl.abs(g1 - tl.load(K + 4)) <= angle_tol)
    match = match & (tl.abs(g2 - tl.load(K + 5)) <= angle_tol)

    pc = CELL + i * 6
    tl.store(pc, a, live)
    tl.store(pc + 1, b, live)
    tl.store(pc + 2, c, live)
    tl.store(pc + 3, al, live)
    tl.store(pc + 4, be, live)
    tl.store(pc + 5, ga, live)
    pb = B + i * 9
    tl.store(pb, q00, live)
    tl.store(pb + 1, q10, live)
    tl.store(pb + 2, q20, live)
    tl.store(pb + 3, q01, live)
    tl.store(pb + 4, q11, live)
    tl.store(pb + 5, q21, live)
    tl.store(pb + 6, q02, live)
    tl.store(pb + 7, q12, live)
    tl.store(pb + 8, q22, live)
    pu = U + i * 9
    tl.store(pu, a00 * r00 + a01 * r10 + a02 * r20, live)
    tl.store(pu + 1, a00 * r01 + a01 * r11 + a02 * r21, live)
    tl.store(pu + 2, a00 * r02 + a01 * r12 + a02 * r22, live)
    tl.store(pu + 3, a10 * r00 + a11 * r10 + a12 * r20, live)
    tl.store(pu + 4, a10 * r01 + a11 * r11 + a12 * r21, live)
    tl.store(pu + 5, a10 * r02 + a11 * r12 + a12 * r22, live)
    tl.store(pu + 6, a20 * r00 + a21 * r10 + a22 * r20, live)
    tl.store(pu + 7, a20 * r01 + a21 * r11 + a22 * r21, live)
    tl.store(pu + 8, a20 * r02 + a21 * r12 + a22 * r22, live)
    tl.store(VALID + i, ok.to(tl.uint8), live)
    tl.store(MATCH + i, match.to(tl.uint8), live)


def cell_check(A: torch.Tensor, K: torch.Tensor):
    """A (C, 3, 3) float32 or float64 and K (8,) float64 on one CUDA device ->
    cell (C, 6) float64, B, U (C, 3, 3) in A's dtype, valid, match (C,) bool."""
    n, device = A.shape[0], A.device
    cell = torch.empty((n, 6), dtype=torch.float64, device=device)
    B = torch.empty((n, 3, 3), dtype=A.dtype, device=device)
    U = torch.empty_like(B)
    valid = torch.empty(n, dtype=torch.uint8, device=device)
    match = torch.empty_like(valid)
    if n:
        with torch.cuda.device(device):
            cell_check_kernel[(triton.cdiv(n, BLOCK),)](
                A.contiguous(), K, cell, B, U, valid, match, n, BLOCK=BLOCK, enable_fp_fusion=False
            )
    return cell, B, U, valid.view(torch.bool), match.view(torch.bool)
