//! project: lab-frame q to detector (row, col) (probixi/steps/project).
//!
//! `project_f32` and `project_f64` compute in the dtype of their inputs, like
//! the torch reference: q (N, 3), bases (P, 10), consts (5,) -> xy (N, 2).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

macro_rules! project_impl {
    ($name:ident, $t:ty) => {
        /// (row, col) where S = lambda q + s0 meets the plane z = clen. With
        /// panels, the first panel the ray lands on (with S_z > 0) wins and a
        /// ray on no panel is NaN; without, the beam-centre map.
        #[pyfunction]
        #[pyo3(signature = (q, bases, consts, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            q: PyReadonlyArray2<'py, $t>,
            bases: PyReadonlyArray2<'py, $t>,
            consts: PyReadonlyArray1<'py, $t>,
            n_threads: usize,
        ) -> PyResult<Bound<'py, PyAny>> {
            let (n, qc) = (q.as_array().nrows(), q.as_array().ncols());
            let (np_, bc) = (bases.as_array().nrows(), bases.as_array().ncols());
            if qc != 3 || (np_ > 0 && bc != 10) || consts.len()? != 5 {
                return Err(PyValueError::new_err("q (N, 3), bases (P, 10), consts (5,)"));
            }
            let qs = q.as_slice()?;
            let b = bases.as_slice()?;
            let c = consts.as_slice()?;
            let (bc_row, bc_col, pix, clen, wl) = (c[0], c[1], c[2], c[3], c[4]);
            let one: $t = 1.0;
            let zero: $t = 0.0;
            // the reference's clamp_min(1e-30), the double rounded to this dtype
            let tiny: $t = 1e-30_f64 as $t;
            let inv = one / wl;
            let mut out = vec![0.0 as $t; n * 2];
            py.detach(|| {
                in_pool(n_threads, || {
                    out.par_chunks_mut(2).enumerate().for_each(|(i, o)| {
                        // the same operations, in the same order, as the reference
                        let sx = qs[3 * i] / inv;
                        let sy = qs[3 * i + 1] / inv;
                        let sz = qs[3 * i + 2] / inv + one;
                        // clamp_min propagates NaN; f32::max would not
                        let szc = if sz.is_nan() || sz >= tiny { sz } else { tiny };
                        let scale = clen / szc;
                        let x_pix = (sx * scale) / pix;
                        let y_pix = (sy * scale) / pix;
                        if np_ == 0 {
                            o[0] = y_pix + bc_row;
                            o[1] = x_pix + bc_col;
                            return;
                        }
                        let (mut row, mut col) = (<$t>::NAN, <$t>::NAN);
                        if sz > zero {
                            for k in 0..np_ {
                                let r = &b[10 * k..10 * k + 10];
                                let (min_ss, max_ss, min_fs, max_fs) = (r[0], r[1], r[2], r[3]);
                                let (cx, cy, fsx, fsy, ssx, ssy) = (r[4], r[5], r[6], r[7], r[8], r[9]);
                                let det = fsx * ssy - ssx * fsy;
                                let rx = x_pix - cx;
                                let ry = y_pix - cy;
                                let fs_j = (ssy * rx - ssx * ry) / det;
                                let ss_i = (-fsy * rx + fsx * ry) / det;
                                if fs_j >= zero
                                    && fs_j <= max_fs - min_fs
                                    && ss_i >= zero
                                    && ss_i <= max_ss - min_ss
                                {
                                    row = min_ss + ss_i;
                                    col = min_fs + fs_j;
                                    break;
                                }
                            }
                        }
                        o[0] = row;
                        o[1] = col;
                    })
                })
            })?;
            Ok(PyArray1::from_vec(py, out).reshape([n, 2])?.into_any())
        }
    };
}

project_impl!(project_f32, f32);
project_impl!(project_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(project_f32, m)?)?;
    m.add_function(wrap_pyfunction!(project_f64, m)?)?;
    Ok(())
}
