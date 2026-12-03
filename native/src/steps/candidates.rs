//! candidates: the candidate stage of indexing (probixi/steps/rank, take,
//! first_pass), on padded (F, K) arrays, one row per frame.
//!
//! - `candidates_rank_f32`, `candidates_rank_f64`: soft, rmsd (F, K) in that
//!   dtype, n_indexed (F, K) int64, valid (F, K) bool, min_indexed -> order
//!   (F, K) int64, n_eligible (F,) int64. The score `soft - rmsd / (1e3
//!   max(rmsd_max, 1e-12))` is computed as the torch reference does, in that
//!   dtype, and each frame is sorted stably: eligible first, then by score
//!   (NaN highest, -0 equal to +0), then by index.
//! - `candidates_take`: order (F, K) int64, n_eligible (F,) int64, start,
//!   count -> index (F, count) int64 (`order[f, min(start + c, K - 1)]`, 0
//!   when K = 0), real (F, count) bool (`start + c < n_eligible[f]`).
//! - `candidates_first_pass`: passed (F, R) bool -> col (F,) int64 (the first
//!   true column, else 0), hit (F,) bool.

use std::cmp::Ordering;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// A frame with at least this many candidates is sorted by the pool, not by
/// its own task.
const PAR_SORT: usize = 1 << 13;
/// Elements (take) or frames (first_pass) per rayon task, at least.
const MIN_LEN: usize = 1 << 10;

macro_rules! rank_impl {
    ($name:ident, $t:ty) => {
        /// order (F, K) and n_eligible (F,) of every frame's candidates.
        #[pyfunction]
        #[pyo3(signature = (soft, rmsd, n_indexed, valid, min_indexed, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            soft: PyReadonlyArray2<'py, $t>,
            rmsd: PyReadonlyArray2<'py, $t>,
            n_indexed: PyReadonlyArray2<'py, i64>,
            valid: PyReadonlyArray2<'py, bool>,
            min_indexed: i64,
            n_threads: usize,
        ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
            let (f, k) = soft.as_array().dim();
            if rmsd.as_array().dim() != (f, k)
                || n_indexed.as_array().dim() != (f, k)
                || valid.as_array().dim() != (f, k)
            {
                return Err(PyValueError::new_err(
                    "soft, rmsd, n_indexed and valid (F, K) of one shape",
                ));
            }
            let s = soft.as_slice()?;
            let r = rmsd.as_slice()?;
            let n = n_indexed.as_slice()?;
            let v = valid.as_slice()?;
            // torch casts its host scalars to the dtype
            let floor = 1e-12_f64 as $t;
            let scale: $t = 1e3;
            let mut order = vec![0i64; f * k];
            let mut n_eligible = vec![0i64; f];
            if f > 0 && k > 0 {
                py.detach(|| {
                    in_pool(n_threads, || {
                        order
                            .par_chunks_mut(k)
                            .zip(n_eligible.par_iter_mut())
                            .enumerate()
                            .for_each(|(fi, (o, ne))| {
                                let at = fi * k..fi * k + k;
                                let (s, r, n, v) = (&s[at.clone()], &r[at.clone()], &n[at.clone()], &v[at]);
                                // amax of where(valid, rmsd, 0) keeps NaN, so does clamp_min
                                let mut mx = <$t>::NEG_INFINITY;
                                let mut nan = false;
                                for i in 0..k {
                                    let x: $t = if v[i] { r[i] } else { 0.0 };
                                    if x.is_nan() {
                                        nan = true;
                                    } else if x > mx {
                                        mx = x;
                                    }
                                }
                                if nan {
                                    mx = <$t>::NAN;
                                }
                                if mx < floor {
                                    mx = floor;
                                }
                                let denom = mx * scale;
                                let score: Vec<$t> = (0..k)
                                    .map(|i| if v[i] { s[i] - r[i] / denom } else { <$t>::NEG_INFINITY })
                                    .collect();
                                let elig: Vec<bool> = (0..k).map(|i| v[i] && n[i] >= min_indexed).collect();
                                let cmp = |a: &usize, b: &usize| -> Ordering {
                                    let (a, b) = (*a, *b);
                                    // eligible (true) first
                                    elig[b]
                                        .cmp(&elig[a])
                                        .then_with(|| {
                                            let (x, y) = (score[a], score[b]);
                                            match (x.is_nan(), y.is_nan()) {
                                                (true, true) => Ordering::Equal,
                                                (true, false) => Ordering::Less,
                                                (false, true) => Ordering::Greater,
                                                _ if x > y => Ordering::Less,
                                                _ if x < y => Ordering::Greater,
                                                _ => Ordering::Equal,
                                            }
                                        })
                                        .then(a.cmp(&b))
                                };
                                let mut idx: Vec<usize> = (0..k).collect();
                                if k >= PAR_SORT {
                                    idx.par_sort_by(cmp);
                                } else {
                                    idx.sort_by(cmp);
                                }
                                for (slot, i) in o.iter_mut().zip(idx) {
                                    *slot = i as i64;
                                }
                                *ne = elig.iter().filter(|e| **e).count() as i64;
                            })
                    })
                })?;
            }
            Ok((
                PyArray1::from_vec(py, order).reshape([f, k])?.into_any(),
                PyArray1::from_vec(py, n_eligible).into_any(),
            ))
        }
    };
}

rank_impl!(candidates_rank_f32, f32);
rank_impl!(candidates_rank_f64, f64);

/// index and real (F, count) of ranks start .. start + count - 1.
#[pyfunction]
#[pyo3(signature = (order, n_eligible, start, count, n_threads=1))]
fn candidates_take<'py>(
    py: Python<'py>,
    order: PyReadonlyArray2<'py, i64>,
    n_eligible: PyReadonlyArray1<'py, i64>,
    start: i64,
    count: usize,
    n_threads: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (f, k) = order.as_array().dim();
    if n_eligible.as_array().len() != f {
        return Err(PyValueError::new_err("order (F, K) and n_eligible (F,)"));
    }
    if start < 0 {
        return Err(PyValueError::new_err("start must be >= 0"));
    }
    let o = order.as_slice()?;
    let ne = n_eligible.as_slice()?;
    let mut index = vec![0i64; f * count];
    let mut real = vec![false; f * count];
    if f > 0 && count > 0 {
        py.detach(|| {
            in_pool(n_threads, || {
                index
                    .par_iter_mut()
                    .zip(real.par_iter_mut())
                    .enumerate()
                    .with_min_len(MIN_LEN)
                    .for_each(|(e, (ix, re))| {
                        let (fi, c) = (e / count, e % count);
                        let rank = start.saturating_add(c as i64);
                        if k > 0 {
                            *ix = o[fi * k + rank.min(k as i64 - 1) as usize];
                        }
                        *re = rank < ne[fi];
                    })
            })
        })?;
    }
    Ok((
        PyArray1::from_vec(py, index).reshape([f, count])?.into_any(),
        PyArray1::from_vec(py, real).reshape([f, count])?.into_any(),
    ))
}

/// col (F,) and hit (F,): each row's first true column.
#[pyfunction]
#[pyo3(signature = (passed, n_threads=1))]
fn candidates_first_pass<'py>(
    py: Python<'py>,
    passed: PyReadonlyArray2<'py, bool>,
    n_threads: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (f, r) = passed.as_array().dim();
    let p = passed.as_slice()?;
    let mut col = vec![0i64; f];
    let mut hit = vec![false; f];
    if f > 0 && r > 0 {
        py.detach(|| {
            in_pool(n_threads, || {
                col.par_iter_mut()
                    .zip(hit.par_iter_mut())
                    .enumerate()
                    .with_min_len(MIN_LEN)
                    .for_each(|(fi, (c, h))| {
                        if let Some(j) = p[fi * r..fi * r + r].iter().position(|x| *x) {
                            *c = j as i64;
                            *h = true;
                        }
                    })
            })
        })?;
    }
    Ok((PyArray1::from_vec(py, col).into_any(), PyArray1::from_vec(py, hit).into_any()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(candidates_rank_f32, m)?)?;
    m.add_function(wrap_pyfunction!(candidates_rank_f64, m)?)?;
    m.add_function(wrap_pyfunction!(candidates_take, m)?)?;
    m.add_function(wrap_pyfunction!(candidates_first_pass, m)?)?;
    Ok(())
}
