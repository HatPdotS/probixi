//! filter_blobs: which blobs pass the size, shape and peakedness cuts
//! (probixi/steps/filter_blobs).
//!
//! `filter_blobs_f32` and `filter_blobs_f64` compute in the dtype of the float
//! inputs, as the torch reference does on the CPU: size (n,) int64,
//! eccentricity, peakedness (n,) and response_max (n,) or None -> keep (n,)
//! bool, cap (n,). The host floats are cast to that dtype first, as torch casts
//! a host scalar. With the footprint on, cap = max(size_hi, c ln(max(R / T, 1)))
//! keeping NaN and size is compared with it in that dtype; otherwise cap =
//! size_hi and the comparison is between integers.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// Blobs per rayon task.
const CHUNK: usize = 1 << 14;

macro_rules! filter_blobs_impl {
    ($name:ident, $t:ty) => {
        /// keep (n,) bool and cap (n,) of every blob.
        #[pyfunction]
        #[pyo3(signature = (
            size, eccentricity, peakedness, response_max, footprint, size_lo, size_hi,
            eccentricity_max, peakedness_min, threshold, footprint_c, n_threads=1
        ))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            size: PyReadonlyArray1<'py, i64>,
            eccentricity: PyReadonlyArray1<'py, $t>,
            peakedness: PyReadonlyArray1<'py, $t>,
            response_max: Option<PyReadonlyArray1<'py, $t>>,
            footprint: bool,
            size_lo: i64,
            size_hi: i64,
            eccentricity_max: f64,
            peakedness_min: f64,
            threshold: f64,
            footprint_c: f64,
            n_threads: usize,
        ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
            let s = size.as_slice()?;
            let e = eccentricity.as_slice()?;
            let p = peakedness.as_slice()?;
            let r: &[$t] = match &response_max {
                Some(a) => a.as_slice()?,
                None => &[],
            };
            let n = s.len();
            if e.len() != n || p.len() != n || (response_max.is_some() && r.len() != n) {
                return Err(PyValueError::new_err(
                    "size, eccentricity, peakedness and response_max (n,) of one length",
                ));
            }
            if footprint && response_max.is_none() {
                return Err(PyValueError::new_err("the footprint cap needs response_max"));
            }
            let (e_max, p_min) = (eccentricity_max as $t, peakedness_min as $t);
            let (thr, c) = (threshold as $t, footprint_c as $t);
            let hi_f = size_hi as $t;
            let one: $t = 1.0;
            let mut keep = vec![false; n];
            let mut cap = vec![hi_f; n];
            if n > 0 {
                py.detach(|| {
                    in_pool(n_threads, || {
                        keep.par_chunks_mut(CHUNK)
                            .zip(cap.par_chunks_mut(CHUNK))
                            .enumerate()
                            .for_each(|(k, (kc, cc))| {
                                let base = k * CHUNK;
                                for j in 0..kc.len() {
                                    let i = base + j;
                                    let size_ok = if footprint {
                                        // clamp_min(1) keeps NaN, as does torch.maximum
                                        let ratio = r[i] / thr;
                                        let ratio = if ratio < one { one } else { ratio };
                                        let fp = c * ratio.ln();
                                        let m = if fp > hi_f || fp.is_nan() { fp } else { hi_f };
                                        cc[j] = m;
                                        (s[i] as $t) <= m
                                    } else {
                                        s[i] <= size_hi
                                    };
                                    kc[j] = s[i] >= size_lo && size_ok && e[i] <= e_max && p[i] >= p_min;
                                }
                            })
                    })
                })?;
            }
            Ok((
                PyArray1::from_vec(py, keep).into_any(),
                PyArray1::from_vec(py, cap).into_any(),
            ))
        }
    };
}

filter_blobs_impl!(filter_blobs_f32, f32);
filter_blobs_impl!(filter_blobs_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(filter_blobs_f32, m)?)?;
    m.add_function(wrap_pyfunction!(filter_blobs_f64, m)?)?;
    Ok(())
}
