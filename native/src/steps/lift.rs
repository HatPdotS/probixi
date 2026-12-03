//! lift: detector (row, col) to lab-frame q (probixi/steps/lift).
//!
//! `lift_f32` and `lift_f64` compute in the dtype of their inputs, like the
//! torch reference: pos (N, 2), bases (P, 10), consts (5,) -> q (N, 3).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

macro_rules! lift_impl {
    ($name:ident, $t:ty) => {
        /// q = (s_hat - s0) / lambda for each (row, col); a position takes the
        /// last panel whose bounds contain it, else the beam-centre map.
        #[pyfunction]
        #[pyo3(signature = (pos, bases, consts, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            pos: PyReadonlyArray2<'py, $t>,
            bases: PyReadonlyArray2<'py, $t>,
            consts: PyReadonlyArray1<'py, $t>,
            n_threads: usize,
        ) -> PyResult<Bound<'py, PyAny>> {
            let (n, pc) = (pos.as_array().nrows(), pos.as_array().ncols());
            let (np_, bc) = (bases.as_array().nrows(), bases.as_array().ncols());
            if pc != 2 || (np_ > 0 && bc != 10) || consts.len()? != 5 {
                return Err(PyValueError::new_err("pos (N, 2), bases (P, 10), consts (5,)"));
            }
            let p = pos.as_slice()?;
            let b = bases.as_slice()?;
            let c = consts.as_slice()?;
            let (bc_row, bc_col, pix, clen, wl) = (c[0], c[1], c[2], c[3], c[4]);
            let one: $t = 1.0;
            let inv = one / wl;
            let mut out = vec![0.0 as $t; n * 3];
            py.detach(|| {
                in_pool(n_threads, || {
                    out.par_chunks_mut(3).enumerate().for_each(|(i, o)| {
                        let (row, col) = (p[2 * i], p[2 * i + 1]);
                        let (mut x, mut y) = (col - bc_col, row - bc_row);
                        for k in 0..np_ {
                            let r = &b[10 * k..10 * k + 10];
                            if row >= r[0] && row <= r[1] && col >= r[2] && col <= r[3] {
                                let (fs, ss) = (col - r[2], row - r[0]);
                                x = r[4] + fs * r[6] + ss * r[8];
                                y = r[5] + fs * r[7] + ss * r[9];
                            }
                        }
                        let (x, y) = (x * pix, y * pix);
                        let rr = (x * x + y * y + clen * clen).sqrt();
                        o[0] = (x / rr) * inv;
                        o[1] = (y / rr) * inv;
                        o[2] = (clen / rr - one) * inv;
                    })
                })
            })?;
            Ok(PyArray1::from_vec(py, out).reshape([n, 3])?.into_any())
        }
    };
}

lift_impl!(lift_f32, f32);
lift_impl!(lift_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lift_f32, m)?)?;
    m.add_function(wrap_pyfunction!(lift_f64, m)?)?;
    Ok(())
}
