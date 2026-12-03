//! smooth_logits: the mask-weighted local average of the log odds
//! (probixi/steps/smooth_logits).
//!
//! `smooth_logits_f32` and `smooth_logits_f64` compute in the dtype of their
//! inputs, like the torch reference: logits (B, H, W), taps (k,) with k odd (the
//! 1-D factor `a` of the kernel `outer(a, a)`), and optionally mask (H, W) bool
//! with den (H, W) -> (B, H, W): `sum_window outer(a, a) m logits / den`, or
//! `sum_window outer(a, a) logits` without a mask. The window reflects at the
//! border without repeating the edge pixel, repeatedly for frames narrower than
//! the kernel. One task per output row: the row's column sums go to a scratch
//! row of the worker, padded by reflection, then the row sums to the output;
//! each sum runs over the taps in order, as the reference's.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// `i` reflected into `0..n` (n >= 1) without repeating the edge (-1 -> 1,
/// n -> n - 2), repeatedly further out; n = 1 maps everything to 0.
#[inline]
fn reflect(i: isize, n: usize) -> usize {
    let period = if n > 1 { 2 * (n as isize - 1) } else { 1 };
    let j = i.rem_euclid(period);
    if (j as usize) < n {
        j as usize
    } else {
        (period - j) as usize
    }
}

macro_rules! smooth_logits_impl {
    ($name:ident, $t:ty) => {
        /// The smoothed log odds (B, H, W) of logits (B, H, W).
        #[pyfunction]
        #[pyo3(signature = (logits, taps, mask=None, den=None, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            logits: PyReadonlyArray3<'py, $t>,
            taps: PyReadonlyArray1<'py, $t>,
            mask: Option<PyReadonlyArray2<'py, bool>>,
            den: Option<PyReadonlyArray2<'py, $t>>,
            n_threads: usize,
        ) -> PyResult<Bound<'py, PyAny>> {
            let (b, h, w) = logits.as_array().dim();
            let k = taps.len()?;
            if k % 2 != 1 {
                return Err(PyValueError::new_err("taps (k,) with k odd"));
            }
            match (&mask, &den) {
                (None, _) => {}
                (Some(_), None) => {
                    return Err(PyValueError::new_err("den (H, W) is required with a mask"));
                }
                (Some(m), Some(d)) => {
                    if m.as_array().dim() != (h, w) || d.as_array().dim() != (h, w) {
                        return Err(PyValueError::new_err("logits (B, H, W), mask (H, W), den (H, W)"));
                    }
                }
            }
            let n = b * h * w;
            let mut out = vec![0.0 as $t; n];
            if n > 0 {
                let x = logits.as_slice()?;
                let a = taps.as_slice()?;
                let (m, d): (Option<&[bool]>, Option<&[$t]>) = match (&mask, &den) {
                    (Some(mm), Some(dd)) => (Some(mm.as_slice()?), Some(dd.as_slice()?)),
                    _ => (None, None),
                };
                let r = k / 2;
                py.detach(|| {
                    in_pool(n_threads, || {
                        out.par_chunks_mut(w).enumerate().for_each_init(
                            || (vec![0.0 as $t; w], vec![0.0 as $t; w + 2 * r]),
                            |(col, pad), (row, o)| {
                                let (f, y) = (row / h, row % h);
                                let frame = &x[f * h * w..(f + 1) * h * w];
                                // column sums over the window's rows, reflected at the top and bottom
                                col.iter_mut().for_each(|c| *c = 0.0);
                                for (j, &wt) in a.iter().enumerate() {
                                    let yy = reflect(y as isize + j as isize - r as isize, h);
                                    let xr = &frame[yy * w..(yy + 1) * w];
                                    match m {
                                        Some(m) => {
                                            let mr = &m[yy * w..(yy + 1) * w];
                                            for ((c, &v), &mm) in col.iter_mut().zip(xr).zip(mr) {
                                                *c += wt * (v * (mm as u8 as $t));
                                            }
                                        }
                                        None => {
                                            for (c, &v) in col.iter_mut().zip(xr) {
                                                *c += wt * v;
                                            }
                                        }
                                    }
                                }
                                // the column sums padded by reflection at the left and right
                                for (jj, p) in pad.iter_mut().enumerate() {
                                    *p = col[reflect(jj as isize - r as isize, w)];
                                }
                                // row sums of the column sums
                                for (j, &wt) in a.iter().enumerate() {
                                    for (oo, &v) in o.iter_mut().zip(&pad[j..j + w]) {
                                        *oo += wt * v;
                                    }
                                }
                                if let Some(d) = d {
                                    for (oo, &dd) in o.iter_mut().zip(&d[y * w..(y + 1) * w]) {
                                        *oo /= dd;
                                    }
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

smooth_logits_impl!(smooth_logits_f32, f32);
smooth_logits_impl!(smooth_logits_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(smooth_logits_f32, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_logits_f64, m)?)?;
    Ok(())
}
