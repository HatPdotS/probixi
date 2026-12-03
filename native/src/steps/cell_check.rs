//! cell_check: cell, B and U of many orientation matrices, and the cell match
//! (probixi/steps/cell_check).
//!
//! `cell_check_f32` and `cell_check_f64` take A (C, 3, 3) and the 8 constants of
//! `probixi.steps.cell_check.constants` (the target's sorted edges, its sorted
//! angles, the edge and the angle tolerance) and return (cell (C, 6) float64,
//! B (C, 3, 3), U (C, 3, 3) in A's dtype, valid (C,) bool, match (C,) bool).
//! As the torch reference: the inverses, norms and dot products in A's dtype,
//! the cell and cell_to_B in float64. As the Triton kernel
//! (probixi/kernels/cell_check.py), operation by operation: 3x3 inverses by
//! adjugate over determinant, IEEE division and square root, no fused
//! multiply-adds.

use std::ops::{Add, Div, Mul, Sub};

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// The dtype of A: float32 or float64.
trait Real:
    Copy + Send + Sync + PartialEq + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    fn sqrt(self) -> Self;
    fn to_f64(self) -> f64;
    fn from_f64(x: f64) -> Self;
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    fn sqrt(self) -> f32 {
        f32::sqrt(self)
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f64(x: f64) -> f32 {
        x as f32
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(x: f64) -> f64 {
        x
    }
}

/// Adjugate over determinant (row-major), and the determinant (0: singular).
#[inline(always)]
fn inv3<T: Real>(m: [T; 9]) -> ([T; 9], T) {
    let [a00, a01, a02, a10, a11, a12, a20, a21, a22] = m;
    let c00 = a11 * a22 - a12 * a21;
    let c01 = a02 * a21 - a01 * a22;
    let c02 = a01 * a12 - a02 * a11;
    let c10 = a12 * a20 - a10 * a22;
    let c11 = a00 * a22 - a02 * a20;
    let c12 = a02 * a10 - a00 * a12;
    let c20 = a10 * a21 - a11 * a20;
    let c21 = a01 * a20 - a00 * a21;
    let c22 = a00 * a11 - a01 * a10;
    let det = a00 * c00 + a01 * c10 + a02 * c20;
    (
        [c00 / det, c01 / det, c02 / det, c10 / det, c11 / det, c12 / det, c20 / det, c21 / det, c22 / det],
        det,
    )
}

#[inline(always)]
fn sort3(x: f64, y: f64, z: f64) -> [f64; 3] {
    let lo = x.min(y);
    let mid = x.max(y);
    let hi = mid.max(z);
    let mid = mid.min(z);
    [lo.min(mid), lo.max(mid), hi]
}

/// Clamp to [-1, 1], keeping nan.
#[inline(always)]
fn clamp1(x: f64) -> f64 {
    if x > 1.0 {
        1.0
    } else if x < -1.0 {
        -1.0
    } else {
        x
    }
}

struct Consts {
    edges: [f64; 3],
    angles: [f64; 3],
    edge_tol: f64,
    angle_tol: f64,
}

/// One crystal: writes its cell (6), B (9) and U (9); returns (valid, match).
#[inline(always)]
fn check<T: Real>(a: &[T], k: &Consts, cell: &mut [f64], bo: &mut [T], uo: &mut [T]) -> (bool, bool) {
    let am = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]];

    // B_to_cell: the direct axes are the rows of A^-1 (the columns of (A^T)^-1)
    let (n, det) = inv3(am);
    let norm = |r: usize| (n[3 * r] * n[3 * r] + n[3 * r + 1] * n[3 * r + 1] + n[3 * r + 2] * n[3 * r + 2]).sqrt().to_f64();
    let dot = |r: usize, s: usize| (n[3 * r] * n[3 * s] + n[3 * r + 1] * n[3 * s + 1] + n[3 * r + 2] * n[3 * s + 2]).to_f64();
    let (ea, eb, ec) = (norm(0), norm(1), norm(2));
    let cos_al = dot(1, 2) / (eb * ec);
    let cos_be = dot(0, 2) / (ea * ec);
    let cos_ga = dot(0, 1) / (ea * eb);
    // |nan| <= 1 and |inf| <= 1 are false: finite and in range
    let mut ok = det != T::ZERO && cos_al.abs() <= 1.0 && cos_be.abs() <= 1.0 && cos_ga.abs() <= 1.0;
    let al = clamp1(cos_al).acos();
    let be = clamp1(cos_be).acos();
    let ga = clamp1(cos_ga).acos();

    // cell_to_B in float64: a along x, b in the xy plane
    let (ca, cb, cg, sg) = (al.cos(), be.cos(), ga.cos(), ga.sin());
    ok &= sg.abs() >= 1e-12;
    let sgs = if ok { sg } else { 1.0 };
    let cx = ec * cb;
    let cy = ec * (ca - cb * cg) / sgs;
    let cz2 = ec * ec - cx * cx - cy * cy;
    ok &= cz2 > 0.0;
    let cz = (if cz2 > 0.0 { cz2 } else { 0.0 }).sqrt();
    let (o, z) = (T::ONE, T::ZERO);
    let m = if ok {
        [
            T::from_f64(ea),
            T::from_f64(eb * cg),
            T::from_f64(cx),
            z,
            T::from_f64(eb * sg),
            T::from_f64(cy),
            z,
            z,
            T::from_f64(cz),
        ]
    } else {
        [o, z, z, z, o, z, z, z, o]
    };

    // B = Mc^-T and U = A B^-1, in A's dtype
    let (q, det_m) = inv3(m);
    let bm = [q[0], q[3], q[6], q[1], q[4], q[7], q[2], q[5], q[8]];
    let (r, det_b) = inv3(bm);
    ok &= det_m != T::ZERO && det_b != T::ZERO;
    bo.copy_from_slice(&bm);
    for i in 0..3 {
        for j in 0..3 {
            uo[3 * i + j] = am[3 * i] * r[j] + am[3 * i + 1] * r[3 + j] + am[3 * i + 2] * r[6 + j];
        }
    }
    cell.copy_from_slice(&[ea, eb, ec, al, be, ga]);

    // the match: sorted edges and angles against the target's
    let e = sort3(ea, eb, ec);
    let g = sort3(al, be, ga);
    let mut matched = ok;
    for j in 0..3 {
        matched &= (e[j] - k.edges[j]).abs() / k.edges[j] <= k.edge_tol;
        matched &= (g[j] - k.angles[j]).abs() <= k.angle_tol;
    }
    (ok, matched)
}

macro_rules! cell_check_impl {
    ($name:ident, $t:ty) => {
        /// cell, B, U, valid and match of each orientation matrix (see the module).
        #[pyfunction]
        #[pyo3(signature = (a, consts, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            a: PyReadonlyArray3<'py, $t>,
            consts: PyReadonlyArray1<'py, f64>,
            n_threads: usize,
        ) -> PyResult<(
            Bound<'py, PyArray2<f64>>,
            Bound<'py, PyArray3<$t>>,
            Bound<'py, PyArray3<$t>>,
            Bound<'py, PyArray1<bool>>,
            Bound<'py, PyArray1<bool>>,
        )> {
            let (n, rows, cols) = a.as_array().dim();
            if rows != 3 || cols != 3 || consts.len()? != 8 {
                return Err(PyValueError::new_err("A (C, 3, 3), consts (8,)"));
            }
            let src = a.as_slice()?;
            let c = consts.as_slice()?;
            let k = Consts {
                edges: [c[0], c[1], c[2]],
                angles: [c[3], c[4], c[5]],
                edge_tol: c[6],
                angle_tol: c[7],
            };
            let mut cell = vec![0.0f64; n * 6];
            let mut b = vec![<$t as Real>::ZERO; n * 9];
            let mut u = vec![<$t as Real>::ZERO; n * 9];
            let mut valid = vec![false; n];
            let mut matched = vec![false; n];
            py.detach(|| {
                in_pool(n_threads, || {
                    cell.par_chunks_mut(6)
                        .zip(b.par_chunks_mut(9))
                        .zip(u.par_chunks_mut(9))
                        .zip(valid.par_iter_mut())
                        .zip(matched.par_iter_mut())
                        .with_min_len(256)
                        .enumerate()
                        .for_each(|(i, ((((ci, bi), ui), vi), mi))| {
                            let (v, m) = check(&src[9 * i..9 * i + 9], &k, ci, bi, ui);
                            *vi = v;
                            *mi = m;
                        })
                })
            })?;
            Ok((
                PyArray1::from_vec(py, cell).reshape([n, 6])?,
                PyArray1::from_vec(py, b).reshape([n, 3, 3])?,
                PyArray1::from_vec(py, u).reshape([n, 3, 3])?,
                PyArray1::from_vec(py, valid),
                PyArray1::from_vec(py, matched),
            ))
        }
    };
}

cell_check_impl!(cell_check_f32, f32);
cell_check_impl!(cell_check_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cell_check_f32, m)?)?;
    m.add_function(wrap_pyfunction!(cell_check_f64, m)?)?;
    Ok(())
}
