//! matched_filter: one matched-filter kernel's response on a stack of z maps
//! (probixi/steps/matched_filter).
//!
//! `matched_filter_f32` and `matched_filter_f64` compute in the dtype of their
//! inputs, like the torch reference: z (B, H, W), taps (k,) with k odd (the 1-D
//! factor `a` of the unit-norm kernel `u = outer(a, a)`), mask (H, W) bool,
//! den (H, W), scale -> T (B, H, W) with
//! `T = sum_window u m z / sqrt(max(den, 1e-12)) / scale`, zero-padded at the
//! border. One task per output row: the row's column sums go to a scratch row
//! of the worker, then the row sums to the output.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

macro_rules! matched_filter_impl {
    ($name:ident, $t:ty) => {
        /// The matched-filter response T (B, H, W) of z (B, H, W).
        #[pyfunction]
        #[pyo3(signature = (z, taps, mask, den, scale=1.0, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            z: PyReadonlyArray3<'py, $t>,
            taps: PyReadonlyArray1<'py, $t>,
            mask: PyReadonlyArray2<'py, bool>,
            den: PyReadonlyArray2<'py, $t>,
            scale: f64,
            n_threads: usize,
        ) -> PyResult<Bound<'py, PyAny>> {
            let (b, h, w) = z.as_array().dim();
            let k = taps.len()?;
            if k % 2 != 1 {
                return Err(PyValueError::new_err("taps (k,) with k odd"));
            }
            if mask.as_array().dim() != (h, w) || den.as_array().dim() != (h, w) {
                return Err(PyValueError::new_err("z (B, H, W), mask (H, W), den (H, W)"));
            }
            let n = b * h * w;
            let mut out = vec![0.0 as $t; n];
            if n > 0 {
                let zv = z.as_slice()?;
                let a = taps.as_slice()?;
                let m = mask.as_slice()?;
                let d = den.as_slice()?;
                let r = k / 2;
                let floor: $t = 1e-12;
                let sc = scale as $t;
                let scaled = scale != 1.0;
                py.detach(|| {
                    in_pool(n_threads, || {
                        out.par_chunks_mut(w).enumerate().for_each_init(
                            || vec![0.0 as $t; w + 2 * r],
                            |tmp, (row, o)| {
                                let (f, y) = (row / h, row % h);
                                let frame = &zv[f * h * w..(f + 1) * h * w];
                                // column sums over the window's rows, zero-padded by r on each side
                                tmp.iter_mut().for_each(|t| *t = 0.0);
                                let lo = y.saturating_sub(r);
                                let hi = (y + r).min(h - 1);
                                for yy in lo..=hi {
                                    let wt = a[yy + r - y];
                                    let zr = &frame[yy * w..(yy + 1) * w];
                                    let mr = &m[yy * w..(yy + 1) * w];
                                    for ((t, &zz), &mm) in tmp[r..r + w].iter_mut().zip(zr).zip(mr) {
                                        *t += wt * (zz * (mm as u8 as $t));
                                    }
                                }
                                // row sums of the column sums
                                for (j, &wt) in a.iter().enumerate() {
                                    for (oo, &t) in o.iter_mut().zip(&tmp[j..j + w]) {
                                        *oo += wt * t;
                                    }
                                }
                                let dr = &d[y * w..(y + 1) * w];
                                for (oo, &dd) in o.iter_mut().zip(dr) {
                                    // clamp_min as torch: NaN passes through
                                    let dd = if dd < floor { floor } else { dd };
                                    let v = *oo / dd.sqrt();
                                    *oo = if scaled { v / sc } else { v };
                                }
                            },
                        )
                    })
                })?;
            }
            Ok(PyArray1::from_vec(py, out).reshape([b, h, w])?.into_any())
        }
    };
}

matched_filter_impl!(matched_filter_f32, f32);
matched_filter_impl!(matched_filter_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(matched_filter_f32, m)?)?;
    m.add_function(wrap_pyfunction!(matched_filter_f64, m)?)?;
    Ok(())
}
