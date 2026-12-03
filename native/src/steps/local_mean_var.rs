//! local_mean_var: masked mean and variance of the clipped residual over the
//! box annulus inner < |offset|_inf <= outer (probixi/steps/local_mean_var).
//!
//! `local_mean_var_f32` and `local_mean_var_f64` compute in the dtype of their
//! inputs, like the torch reference: residual (B, H, W), mask (H, W), count
//! (H, W) or None, clip (1 or B, H, W) or None -> mean, var (B, H, W).
//!
//! One output row per task: the sums down the rows of `r m` and `r^2 m` over
//! the outer and the inner box (r = min(residual, clip)), then the sums of
//! those along the columns, each in the reference's order (offset -R to R,
//! zero outside the frame), without fused multiply-adds; then
//! mean = (So - Si) / count and var = max((S2o - S2i) / count - mean^2, 0).
//! `outer` is at least 0; `inner` is -1 for no inner box.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

macro_rules! local_mean_var_impl {
    ($name:ident, $t:ty) => {
        #[pyfunction]
        #[pyo3(signature = (residual, mask, count, clip, outer, inner, n_threads=1))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            residual: PyReadonlyArray3<'py, $t>,
            mask: PyReadonlyArray2<'py, $t>,
            count: Option<PyReadonlyArray2<'py, $t>>,
            clip: Option<PyReadonlyArray3<'py, $t>>,
            outer: i64,
            inner: i64,
            n_threads: usize,
        ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
            let shape = residual.as_array().shape().to_vec();
            let (b, h, w) = (shape[0], shape[1], shape[2]);
            if mask.as_array().shape() != [h, w].as_slice() {
                return Err(PyValueError::new_err("mask must be (H, W)"));
            }
            if let Some(c) = &count {
                if c.as_array().shape() != [h, w].as_slice() {
                    return Err(PyValueError::new_err("count must be (H, W)"));
                }
            }
            let clip_frames = match &clip {
                Some(c) => {
                    let s = c.as_array().shape().to_vec();
                    if s[1] != h || s[2] != w || (s[0] != 1 && s[0] != b) {
                        return Err(PyValueError::new_err("clip must be (1, H, W) or (B, H, W)"));
                    }
                    s[0]
                }
                None => 0,
            };
            if outer < 0 || inner < -1 {
                return Err(PyValueError::new_err("outer >= 0 and inner >= -1"));
            }
            let n = b * h * w;
            let mut mean = vec![0.0 as $t; n];
            let mut var = vec![0.0 as $t; n];
            if n > 0 {
                let res = residual.as_slice()?;
                let msk = mask.as_slice()?;
                let cnt = match &count {
                    Some(c) => Some(c.as_slice()?),
                    None => None,
                };
                let clp = match &clip {
                    Some(c) => Some(c.as_slice()?),
                    None => None,
                };
                let (ro, ri) = (outer as isize, inner as isize);
                let r = ro.max(ri).max(0);
                let (hh, ww) = (h as isize, w as isize);
                py.detach(|| {
                    in_pool(n_threads, || {
                        // the count when none is given: max(sum_A m, 1), once for every frame
                        let own: Option<Vec<$t>> = match cnt {
                            Some(_) => None,
                            None => {
                                let mut c = vec![0.0 as $t; h * w];
                                c.par_chunks_mut(w).enumerate().for_each_init(
                                    || vec![0.0 as $t; 4 * w],
                                    |buf, (y, row)| {
                                        buf.fill(0.0);
                                        let (vo, rest) = buf.split_at_mut(w);
                                        let (vi, rest) = rest.split_at_mut(w);
                                        let (so, si) = rest.split_at_mut(w);
                                        for d in -r..=r {
                                            let yy = y as isize + d;
                                            if yy < 0 || yy >= hh {
                                                continue;
                                            }
                                            let mr = &msk[yy as usize * w..(yy as usize + 1) * w];
                                            if d.abs() <= ro {
                                                for x in 0..w {
                                                    vo[x] += mr[x];
                                                }
                                            }
                                            if d.abs() <= ri {
                                                for x in 0..w {
                                                    vi[x] += mr[x];
                                                }
                                            }
                                        }
                                        for d in -r..=r {
                                            let (x0, x1) = ((-d).max(0), (ww - d).min(ww));
                                            for x in x0..x1 {
                                                let xx = (x + d) as usize;
                                                if d.abs() <= ro {
                                                    so[x as usize] += vo[xx];
                                                }
                                                if d.abs() <= ri {
                                                    si[x as usize] += vi[xx];
                                                }
                                            }
                                        }
                                        for x in 0..w {
                                            let v = so[x] - si[x];
                                            row[x] = if v < 1.0 { 1.0 } else { v };
                                        }
                                    },
                                );
                                Some(c)
                            }
                        };
                        let cnt: &[$t] = match (&own, cnt) {
                            (Some(c), _) => c.as_slice(),
                            (None, Some(c)) => c,
                            (None, None) => unreachable!(),
                        };
                        mean.par_chunks_mut(w)
                            .zip(var.par_chunks_mut(w))
                            .enumerate()
                            .for_each_init(
                                || vec![0.0 as $t; 8 * w],
                                |buf, (row_index, (mrow, vrow))| {
                                    let (f, y) = (row_index / h, row_index % h);
                                    let frame = &res[f * h * w..(f + 1) * h * w];
                                    let cf = clp.map(|c| {
                                        let g = if clip_frames == 1 { 0 } else { f };
                                        &c[g * h * w..(g + 1) * h * w]
                                    });
                                    buf.fill(0.0);
                                    let (vo, rest) = buf.split_at_mut(w);
                                    let (vi, rest) = rest.split_at_mut(w);
                                    let (v2o, rest) = rest.split_at_mut(w);
                                    let (v2i, rest) = rest.split_at_mut(w);
                                    let (so, rest) = rest.split_at_mut(w);
                                    let (si, rest) = rest.split_at_mut(w);
                                    let (s2o, s2i) = rest.split_at_mut(w);
                                    // down the rows
                                    for d in -r..=r {
                                        let yy = y as isize + d;
                                        if yy < 0 || yy >= hh {
                                            continue;
                                        }
                                        let at = yy as usize * w;
                                        let xr = &frame[at..at + w];
                                        let mr = &msk[at..at + w];
                                        let cr = cf.map(|c| &c[at..at + w]);
                                        let (in_o, in_i) = (d.abs() <= ro, d.abs() <= ri);
                                        for x in 0..w {
                                            let mut v = xr[x];
                                            if let Some(cr) = cr {
                                                // torch.minimum: NaN in either gives NaN
                                                let c = cr[x];
                                                if v > c || c.is_nan() {
                                                    v = c;
                                                }
                                            }
                                            let rm = v * mr[x];
                                            let rm2 = v * rm;
                                            if in_o {
                                                vo[x] += rm;
                                                v2o[x] += rm2;
                                            }
                                            if in_i {
                                                vi[x] += rm;
                                                v2i[x] += rm2;
                                            }
                                        }
                                    }
                                    // along the columns
                                    for d in -r..=r {
                                        let (x0, x1) = ((-d).max(0), (ww - d).min(ww));
                                        let (in_o, in_i) = (d.abs() <= ro, d.abs() <= ri);
                                        for x in x0..x1 {
                                            let xx = (x + d) as usize;
                                            let x = x as usize;
                                            if in_o {
                                                so[x] += vo[xx];
                                                s2o[x] += v2o[xx];
                                            }
                                            if in_i {
                                                si[x] += vi[xx];
                                                s2i[x] += v2i[xx];
                                            }
                                        }
                                    }
                                    let cr = &cnt[y * w..(y + 1) * w];
                                    for x in 0..w {
                                        let m = (so[x] - si[x]) / cr[x];
                                        let e2 = (s2o[x] - s2i[x]) / cr[x];
                                        let v = e2 - m * m;
                                        mrow[x] = m;
                                        vrow[x] = if v < 0.0 { 0.0 } else { v }; // clamp_min(0); NaN passes
                                    }
                                },
                            );
                    })
                })?;
            }
            let mean = PyArray1::from_vec(py, mean).reshape([b, h, w])?.into_any();
            let var = PyArray1::from_vec(py, var).reshape([b, h, w])?.into_any();
            Ok((mean, var))
        }
    };
}

local_mean_var_impl!(local_mean_var_f32, f32);
local_mean_var_impl!(local_mean_var_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(local_mean_var_f32, m)?)?;
    m.add_function(wrap_pyfunction!(local_mean_var_f64, m)?)?;
    Ok(())
}
