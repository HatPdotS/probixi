//! clean_frames: each pixel of each frame tested against the value flags; a missing
//! pixel takes the fill (probixi/steps/clean_frames).
//!
//! `clean_frames_f32` and `clean_frames_f64` take the values in the compare dtype
//! (f32, or f64 for wide integers): x (B, P), below and above (P,), equal (E, P),
//! fill (P,) or None -> (frames (B, P) in that dtype, ok (B, P) bool). The caller
//! casts the frames to the output dtype.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// pixels per rayon task
const CHUNK: usize = 1 << 16;

macro_rules! clean_impl {
    ($name:ident, $t:ty) => {
        #[pyfunction]
        #[pyo3(signature = (x, below, above, equal, fill=None, n_threads=1))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            x: PyReadonlyArray2<'py, $t>,
            below: PyReadonlyArray1<'py, $t>,
            above: PyReadonlyArray1<'py, $t>,
            equal: PyReadonlyArray2<'py, $t>,
            fill: Option<PyReadonlyArray1<'py, $t>>,
            n_threads: usize,
        ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
            let (b, p) = (x.as_array().nrows(), x.as_array().ncols());
            let e = equal.as_array().nrows();
            if below.len()? != p || above.len()? != p || (e > 0 && equal.as_array().ncols() != p) {
                return Err(PyValueError::new_err("the flag maps need one value per pixel"));
            }
            let xs = x.as_slice()?;
            let lo = below.as_slice()?;
            let hi = above.as_slice()?;
            let eq = equal.as_slice()?;
            let fl = match &fill {
                Some(f) => {
                    if f.len()? != p {
                        return Err(PyValueError::new_err("fill needs one value per pixel"));
                    }
                    Some(f.as_slice()?)
                }
                None => None,
            };
            let mut out = vec![0.0 as $t; b * p];
            let mut ok = vec![false; b * p];
            py.detach(|| {
                in_pool(n_threads, || {
                    out.par_chunks_mut(CHUNK)
                        .zip(ok.par_chunks_mut(CHUNK))
                        .enumerate()
                        .for_each(|(c, (o, k))| {
                            let start = c * CHUNK;
                            for j in 0..o.len() {
                                let i = start + j;
                                let px = i % p;
                                let v = xs[i];
                                let mut good = v.is_finite() && v >= lo[px] && v <= hi[px];
                                for q in 0..e {
                                    good &= v != eq[q * p + px];
                                }
                                k[j] = good;
                                o[j] = match fl {
                                    Some(f) if !good => f[px],
                                    _ => v,
                                };
                            }
                        })
                })
            })?;
            Ok((
                PyArray1::from_vec(py, out).reshape([b, p])?.into_any(),
                PyArray1::from_vec(py, ok).reshape([b, p])?.into_any(),
            ))
        }
    };
}

clean_impl!(clean_frames_f32, f32);
clean_impl!(clean_frames_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clean_frames_f32, m)?)?;
    m.add_function(wrap_pyfunction!(clean_frames_f64, m)?)?;
    Ok(())
}
