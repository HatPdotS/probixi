//! One crystal of refine_cells in float64, std only.
//!
//! Step for step the algorithm of probixi/steps/refine_cells/reference.py (and
//! of the Triton kernel, probixi/kernels/refine_cell.py): Levenberg-Marquardt
//! over the axis-angle rotation and the template's free cell parameters, each
//! peak's residual whitened across and along the scattered beam, a Gaussian
//! prior of a third of the cell-match window on each cell parameter, and the
//! hkl reassigned between rounds. Each round's loss is quadratic in A,
//! `const + 2 P.dA + dA.Q dA`, so a step's candidate is scored without another
//! pass over the peaks.
//!
//! NaN semantics follow the reference: unselected peaks are multiplied by 0
//! (not skipped), `clamp_min` and `maximum` keep a NaN, so a crystal with no
//! inliers or a singular start gives the reference's output, not a guess.

/// A 3x3 matrix, row-major.
pub type M3 = [f64; 9];

const EYE: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

/// The step's `Params`, with the template's free cell parameters as `t`:
/// free parameter `l` is `t[6 l .. 6 l + 6]` (column `l` of T, p = p0 + T x).
pub struct Params<'a> {
    pub t: &'a [f64],
    pub q_tolerance: f64,
    pub iters: usize,
    pub rounds: usize,
    pub edge_tolerance: f64,
    pub angle_tolerance: f64,
}

/// One crystal's result; its hkl and inliers are written to the caller's slices.
pub struct Refined {
    pub a: M3,
    pub rmsd: f64,
    pub improved: bool,
    pub dead: bool,
}

/// `torch.clamp_min`: a NaN stays NaN.
#[inline]
fn clamp_min(x: f64, lo: f64) -> f64 {
    if x < lo {
        lo
    } else {
        x
    }
}

/// `torch.maximum`: NaN if either is.
#[inline]
fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

#[inline]
fn mm(a: &M3, b: &M3) -> M3 {
    let mut c = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
        }
    }
    c
}

#[inline]
fn transpose(a: &M3) -> M3 {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

/// The adjugate over the determinant, and the determinant (0: singular; the
/// inverse is then inf or NaN), as the Triton kernel's `inv3`.
#[inline]
fn inv3(a: &M3) -> (M3, f64) {
    let c00 = a[4] * a[8] - a[5] * a[7];
    let c01 = a[2] * a[7] - a[1] * a[8];
    let c02 = a[1] * a[5] - a[2] * a[4];
    let c10 = a[5] * a[6] - a[3] * a[8];
    let c11 = a[0] * a[8] - a[2] * a[6];
    let c12 = a[2] * a[3] - a[0] * a[5];
    let c20 = a[3] * a[7] - a[4] * a[6];
    let c21 = a[1] * a[6] - a[0] * a[7];
    let c22 = a[0] * a[4] - a[1] * a[3];
    let det = a[0] * c00 + a[1] * c10 + a[2] * c20;
    (
        [
            c00 / det,
            c01 / det,
            c02 / det,
            c10 / det,
            c11 / det,
            c12 / det,
            c20 / det,
            c21 / det,
            c22 / det,
        ],
        det,
    )
}

#[inline]
fn skew(v: [f64; 3]) -> M3 {
    [0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0]
}

#[inline]
fn apply(a: &M3, h: &[f64; 3]) -> [f64; 3] {
    [
        h[0] * a[0] + h[1] * a[1] + h[2] * a[2],
        h[0] * a[3] + h[1] * a[4] + h[2] * a[5],
        h[0] * a[6] + h[1] * a[7] + h[2] * a[8],
    ]
}

/// Rodrigues R = I + a K + b K^2 of the axis-angle `w` and the left Jacobian
/// J = I + b K + c K^2 of its derivative.
fn rotation(w: [f64; 3]) -> (M3, M3) {
    let (x, y, z) = (w[0], w[1], w[2]);
    let t2 = clamp_min(x * x + y * y + z * z, 1e-24);
    let t = t2.sqrt();
    let half = (0.5 * t).sin();
    let a = t.sin() / t;
    let b = 2.0 * half * half / t2;
    let c = if t < 0.3 {
        1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0
    } else {
        (t - t.sin()) / (t2 * t)
    };
    let k = skew(w);
    let k2 = mm(&k, &k);
    let mut r = [0.0; 9];
    let mut j = [0.0; 9];
    for i in 0..9 {
        r[i] = EYE[i] + a * k[i] + b * k2[i];
        j[i] = EYE[i] + b * k[i] + c * k2[i];
    }
    (r, j)
}

/// The cell's lower triangular B = M^-T (M upper triangular: a along x, b in
/// xy) and dM / dp for each of the six cell parameters.
fn cell_basis(p: &[f64; 6]) -> (M3, [M3; 6]) {
    let (a, b, c, al, be, ga) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    let (ca, cb, cg) = (al.cos(), be.cos(), ga.cos());
    let (sa, sb, sg) = (al.sin(), be.sin(), ga.sin());
    let qy = (ca - cb * cg) / sg;
    let cx = c * cb;
    let cy = c * qy;
    let cz2 = c * c - cx * cx - cy * cy;
    let live = cz2 >= 1e-12;
    let cz = if live { clamp_min(cz2, 1e-12).sqrt() } else { 1e-6 };
    let bm = [
        1.0 / a,
        0.0,
        0.0,
        -cg / (a * sg),
        1.0 / (b * sg),
        0.0,
        (cg * cy - cx * sg) / (a * sg * cz),
        -cy / (b * sg * cz),
        1.0 / cz,
    ];
    let dcy_al = -c * sa / sg;
    let dcy_be = c * sb * cg / sg;
    let dcy_ga = c * (cb - ca * cg) / (sg * sg);
    let dcx_be = -c * sb;
    let dcz = |v: f64| if live { v / cz } else { 0.0 };
    let d0 = dcz(c - cx * cb - cy * qy);
    let d1 = dcz(-cy * dcy_al);
    let d2 = dcz(-(cx * dcx_be + cy * dcy_be));
    let d3 = dcz(-cy * dcy_ga);
    let dm = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, cg, 0.0, 0.0, sg, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, cb, 0.0, 0.0, qy, 0.0, 0.0, d0],
        [0.0, 0.0, 0.0, 0.0, 0.0, dcy_al, 0.0, 0.0, d1],
        [0.0, 0.0, dcx_be, 0.0, 0.0, dcy_be, 0.0, 0.0, d2],
        [0.0, -b * sg, 0.0, 0.0, b * cg, dcy_ga, 0.0, 0.0, d3],
    ];
    (bm, dm)
}

/// The fixed pieces of one crystal's model: A(x) = R(x_rot) U0 B(p0 + T x_cell).
struct Model<'a> {
    u0: M3,
    p0: [f64; 6],
    t: &'a [f64],
    n_dof: usize,
}

impl Model<'_> {
    /// A(x) and D[p] = dA / dx_p (row-major 3x3 each), into `d` (m entries).
    fn eval(&self, x: &[f64], d: &mut [M3]) -> M3 {
        let (r, j) = rotation([x[0], x[1], x[2]]);
        let mut p = [0.0; 6];
        for (k, pk) in p.iter_mut().enumerate() {
            let mut s = 0.0;
            for l in 0..self.n_dof {
                s += x[3 + l] * self.t[6 * l + k];
            }
            *pk = self.p0[k] + s;
        }
        let (b, dm) = cell_basis(&p);
        let a = mm(&r, &mm(&self.u0, &b));
        // rotation: D_p = [J e_p]x A
        for (pp, dp) in d.iter_mut().take(3).enumerate() {
            *dp = mm(&skew([j[pp], j[3 + pp], j[6 + pp]]), &a);
        }
        // cell: D_l = A G_l B with G_l = -sum_k T[k, l] dM_k^T
        for l in 0..self.n_dof {
            let mut g = [0.0; 9];
            for (k, dmk) in dm.iter().enumerate() {
                let tk = self.t[6 * l + k];
                let dmt = transpose(dmk);
                for i in 0..9 {
                    g[i] += tk * dmt[i];
                }
            }
            for gi in g.iter_mut() {
                *gi = -*gi;
            }
            d[3 + l] = mm(&a, &mm(&g, &b));
        }
        a
    }
}

/// Solve H s = b in place (b becomes s) by LU with partial pivoting, as LAPACK's
/// gesv (torch.linalg.solve_ex); true if a pivot is exactly zero (info != 0).
fn solve(h: &mut [f64], b: &mut [f64], m: usize) -> bool {
    let mut singular = false;
    for col in 0..m {
        let mut piv = col;
        let mut best = h[col * m + col].abs();
        for r in col + 1..m {
            let v = h[r * m + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != col {
            for c in 0..m {
                h.swap(col * m + c, piv * m + c);
            }
            b.swap(col, piv);
        }
        let d = h[col * m + col];
        if d == 0.0 {
            singular = true;
            continue;
        }
        for r in col + 1..m {
            let f = h[r * m + col] / d;
            for c in col + 1..m {
                h[r * m + c] -= f * h[col * m + c];
            }
            h[r * m + col] = f;
            b[r] -= f * b[col];
        }
    }
    for col in (0..m).rev() {
        let mut s = b[col];
        for c in col + 1..m {
            s -= h[col * m + c] * b[c];
        }
        b[col] = s / h[col * m + col];
    }
    singular
}

/// Refine one crystal: its starting `a0` (row-major), peaks `q` (n x 3, any
/// float type), starting `hkl` (n x 3) and inliers `indexed` (n), and its
/// wavelength (0 for none). The new hkl and inliers go to `hkl_out` and
/// `indexed_out`.
#[allow(clippy::too_many_arguments)]
pub fn refine<Q: Copy + Into<f64>>(
    a0: &M3,
    q: &[Q],
    hkl: &[i64],
    indexed: &[bool],
    wavelength: f64,
    params: &Params,
    hkl_out: &mut [i64],
    indexed_out: &mut [bool],
) -> Refined {
    let n = indexed.len();
    let n_dof = params.t.len() / 6;
    let t = params.t;
    let m = 3 + n_dof;
    let qv: Vec<[f64; 3]> = (0..n).map(|i| [q[3 * i].into(), q[3 * i + 1].into(), q[3 * i + 2].into()]).collect();
    let mut hp: Vec<[f64; 3]> = (0..n).map(|i| [hkl[3 * i] as f64, hkl[3 * i + 1] as f64, hkl[3 * i + 2] as f64]).collect();
    let mut sel: Vec<bool> = indexed.to_vec();
    let s_of = |s: bool| if s { 1.0 } else { 0.0 };

    // the cell of A0: its real-space axes are the rows of A0^-1
    let (minv, det) = inv3(a0);
    let axis = |i: usize| [minv[3 * i], minv[3 * i + 1], minv[3 * i + 2]];
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let (av, bv, cv) = (axis(0), axis(1), axis(2));
    let edges = [dot(av, av).sqrt(), dot(bv, bv).sqrt(), dot(cv, cv).sqrt()];
    let p0 = [
        edges[0],
        edges[1],
        edges[2],
        (dot(bv, cv) / (edges[1] * edges[2])).acos(),
        (dot(av, cv) / (edges[0] * edges[2])).acos(),
        (dot(av, bv) / (edges[0] * edges[1])).acos(),
    ];
    let (b0, _) = cell_basis(&p0);
    let (b0_inv, det_b) = inv3(&b0);
    let model = Model { u0: mm(a0, &b0_inv), p0, t, n_dof };
    let mut dead = det == 0.0 || det_b == 0.0 || !p0.iter().all(|v| v.is_finite());

    // prior on the free cell parameters: sigma a third of the cell-match window
    let mut width = [params.angle_tolerance / 3.0; 6];
    for k in 0..3 {
        width[k] = params.edge_tolerance * edges[k] / 3.0;
    }
    let tw: Vec<f64> = (0..6 * n_dof).map(|i| t[i] / width[i % 6]).collect(); // tw[6 l + k] = T[k, l] / width[k]
    let mut prior_h = vec![0.0; n_dof * n_dof];
    for l in 0..n_dof {
        for l2 in 0..n_dof {
            let mut s = 0.0;
            for k in 0..6 {
                s += tw[6 * l + k] * tw[6 * l2 + k];
            }
            prior_h[l * n_dof + l2] = s;
        }
    }
    let prior_of = |x: &[f64]| {
        let mut pr = [0.0; 6];
        for (k, prk) in pr.iter_mut().enumerate() {
            for l in 0..n_dof {
                *prk += tw[6 * l + k] * x[3 + l];
            }
        }
        pr
    };

    // unit scattered-beam direction of q + s0 / lambda; zero without a wavelength
    let has_k = wavelength > 0.0;
    let bz = if has_k { 1.0 / clamp_min(wavelength, 1e-30) } else { 0.0 };
    let khat: Vec<[f64; 3]> = qv
        .iter()
        .map(|qi| {
            if !has_k {
                return [0.0; 3];
            }
            let k = [qi[0], qi[1], qi[2] + bz];
            let norm = clamp_min(dot(k, k).sqrt(), 1e-12);
            [k[0] / norm, k[1] / norm, k[2] / norm]
        })
        .collect();

    // squared residuals across and along the beam over the inliers
    let parts = |a: &M3, hp: &[[f64; 3]], sel: &[bool]| {
        let (mut perp2, mut par2) = (0.0, 0.0);
        for i in 0..n {
            let s = s_of(sel[i]);
            let ah = apply(a, &hp[i]);
            let r = [(ah[0] - qv[i][0]) * s, (ah[1] - qv[i][1]) * s, (ah[2] - qv[i][2]) * s];
            let k = khat[i];
            let par = dot(r, k);
            let e = [r[0] - par * k[0], r[1] - par * k[1], r[2] - par * k[2]];
            perp2 += dot(e, e);
            par2 += par * par;
        }
        (perp2, par2)
    };
    let count = |sel: &[bool]| sel.iter().filter(|&&s| s).count();

    // residuals across and along the beam are whitened by their initial RMS
    let (perp2, par2) = parts(a0, &hp, &sel);
    let mut n_sel = count(&sel);
    let ns = n_sel as f64;
    let s_par = clamp_min((par2 / ns).sqrt(), 1e-9);
    let mut s_perp = clamp_min((perp2 / ns / if has_k { 2.0 } else { 3.0 }).sqrt(), 1e-9);
    if has_k {
        s_perp = maximum(s_perp, s_par / 100.0);
    }
    let mean_square = |a: &M3, hp: &[[f64; 3]], sel: &[bool]| {
        let (perp2, par2) = parts(a, hp, sel);
        (perp2 / (s_perp * s_perp) + par2 / (s_par * s_par)) / (4 * count(sel)) as f64
    };
    let before = mean_square(a0, &hp, &sel);
    // W^T W per peak, W = [(I - k k^T) / s_perp; k^T / s_par]
    let wtw: Vec<M3> = khat
        .iter()
        .map(|k| {
            let mut w = [[0.0; 3]; 4];
            for r in 0..3 {
                for c in 0..3 {
                    w[r][c] = (EYE[3 * r + c] - k[r] * k[c]) / s_perp;
                }
            }
            for c in 0..3 {
                w[3][c] = k[c] / s_par;
            }
            let mut out = [0.0; 9];
            for a in 0..3 {
                for b in 0..3 {
                    out[3 * a + b] = w[0][a] * w[0][b] + w[1][a] * w[1][b] + w[2][a] * w[2][b] + w[3][a] * w[3][b];
                }
            }
            out
        })
        .collect();

    let mut theta = vec![0.0; m];
    let mut a_cur = *a0;
    let mut d = vec![[0.0; 9]; m];
    let mut d_c = vec![[0.0; 9]; m];
    let mut h = vec![0.0; m * m];
    let mut g = vec![0.0; m];
    for _ in 0..params.rounds {
        dead |= n_sel * 3 <= m;
        let a_ref = model.eval(&theta, &mut d);
        // the round's loss is const + 2 P.dA + dA.Q dA, dA = A - A_ref:
        // P[(k, j)] = sum s (W^T W d)_k h_j, Q[(k, j), (l, i)] = sum s (W^T W)_kl h_j h_i
        let mut pv = [0.0; 9];
        let mut qq = [0.0; 81];
        for i in 0..n {
            let s = s_of(sel[i]);
            let hi = hp[i];
            let ah = apply(&a_ref, &hi);
            let dd = [ah[0] - qv[i][0], ah[1] - qv[i][1], ah[2] - qv[i][2]];
            let mut ws = wtw[i];
            for v in ws.iter_mut() {
                *v *= s;
            }
            let u = apply(&ws, &dd);
            for k in 0..3 {
                for j in 0..3 {
                    pv[3 * k + j] += u[k] * hi[j];
                }
            }
            for k in 0..3 {
                for l in 0..3 {
                    let w = ws[3 * k + l];
                    for j in 0..3 {
                        let wj = w * hi[j];
                        let row = (3 * k + j) * 9 + 3 * l;
                        qq[row] += wj * hi[0];
                        qq[row + 1] += wj * hi[1];
                        qq[row + 2] += wj * hi[2];
                    }
                }
            }
        }
        // the loss less its part that stays constant within this round
        let energy = |a_x: &M3, x: &[f64]| {
            let mut delta = [0.0; 9];
            for c in 0..9 {
                delta[c] = a_x[c] - a_ref[c];
            }
            let mut lin = 0.0;
            for c in 0..9 {
                lin += delta[c] * pv[c];
            }
            let mut quad = 0.0;
            for c2 in 0..9 {
                let mut s = 0.0;
                for c in 0..9 {
                    s += delta[c] * qq[c * 9 + c2];
                }
                quad += s * delta[c2];
            }
            let pr = prior_of(x);
            2.0 * lin + quad + pr.iter().map(|v| v * v).sum::<f64>()
        };

        a_cur = a_ref;
        let mut x = theta.clone();
        let mut loss = energy(&a_cur, &x);
        let mut lam = 1e-3;
        for _ in 0..params.iters {
            let mut delta = [0.0; 9];
            for c in 0..9 {
                delta[c] = a_cur[c] - a_ref[c];
            }
            let mut rhs = pv;
            for c in 0..9 {
                let mut s = 0.0;
                for c2 in 0..9 {
                    s += qq[c * 9 + c2] * delta[c2];
                }
                rhs[c] += s;
            }
            for p in 0..m {
                let mut s = 0.0;
                for c in 0..9 {
                    s += d[p][c] * rhs[c];
                }
                g[p] = s;
            }
            let pr = prior_of(&x);
            for l in 0..n_dof {
                let mut s = 0.0;
                for k in 0..6 {
                    s += tw[6 * l + k] * pr[k];
                }
                g[3 + l] += s;
            }
            // H = D Q D^T, the prior, and the damping
            for p in 0..m {
                let mut dq = [0.0; 9];
                for c2 in 0..9 {
                    let mut s = 0.0;
                    for c in 0..9 {
                        s += d[p][c] * qq[c * 9 + c2];
                    }
                    dq[c2] = s;
                }
                for p2 in 0..m {
                    let mut s = 0.0;
                    for c2 in 0..9 {
                        s += dq[c2] * d[p2][c2];
                    }
                    h[p * m + p2] = s;
                }
            }
            for l in 0..n_dof {
                for l2 in 0..n_dof {
                    h[(3 + l) * m + 3 + l2] += prior_h[l * n_dof + l2];
                }
            }
            for p in 0..m {
                let hpp = h[p * m + p];
                h[p * m + p] = hpp + (lam * hpp + 1e-18);
            }
            let mut step: Vec<f64> = g.iter().map(|v| -v).collect();
            dead |= solve(&mut h, &mut step, m);
            let cand: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            let a_c = model.eval(&cand, &mut d_c);
            let loss_c = energy(&a_c, &cand);
            if loss_c < loss && cand.iter().all(|v| v.is_finite()) {
                x = cand;
                a_cur = a_c;
                std::mem::swap(&mut d, &mut d_c);
                loss = loss_c;
                lam /= 3.0;
            } else {
                lam *= 10.0;
            }
        }
        theta = x;
        dead |= !a_cur.iter().all(|v| v.is_finite());
        // hkl = round(A^-1 q) and the peaks within q_tolerance of A hkl
        let a_safe = if dead { EYE } else { a_cur };
        let (a_inv, _) = inv3(&a_safe);
        n_sel = 0;
        for i in 0..n {
            let c = apply(&a_inv, &qv[i]);
            let hi = [c[0].round_ties_even(), c[1].round_ties_even(), c[2].round_ties_even()];
            let ah = apply(&a_safe, &hi);
            let dd = [ah[0] - qv[i][0], ah[1] - qv[i][1], ah[2] - qv[i][2]];
            hp[i] = hi;
            sel[i] = dot(dd, dd).sqrt() < params.q_tolerance;
            n_sel += sel[i] as usize;
        }
    }

    dead |= n_sel == 0;
    let improved = mean_square(&a_cur, &hp, &sel) <= before;
    let mut sq = 0.0;
    for i in 0..n {
        let ah = apply(&a_cur, &hp[i]);
        let dd = [ah[0] - qv[i][0], ah[1] - qv[i][1], ah[2] - qv[i][2]];
        sq += dot(dd, dd) * s_of(sel[i]);
    }
    let rmsd = (sq / n_sel as f64).sqrt();
    for i in 0..n {
        for c in 0..3 {
            let v = hp[i][c];
            hkl_out[3 * i + c] = if v.is_finite() { v as i64 } else { 0 };
        }
        indexed_out[i] = sel[i];
    }
    Refined { a: a_cur, rmsd, improved: improved && !dead, dead }
}
