//! pair_cc: correlation of each crystal's intensities with its partners'
//! (probixi/steps/pair_cc).
//!
//! `pair_cc_f32` and `pair_cc_f64` take the values in that dtype and every
//! index array as int64: offsets (n + 1,), keys_a, vals_a, groups_a (Ta,),
//! keys_b, vals_b (Tb,), partners (n, C) -> cc (n, C) in the values' dtype,
//! novl (n, C) int32. Crystal i's reflections are rows offsets[i]..offsets[i+1]
//! of both sides, sorted by key. Sums are float64, as in the torch reference.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// A side whose sum of squared deviations is at most this fraction of its sum
/// of squares has no spread (probixi/steps/pair_cc/reference.py SPREAD).
const SPREAD: f64 = 1e-12;

/// The mean over `n_groups` groups of the Pearson CC on shared keys, and the
/// number shared, for crystal run `a` against partner run `b`. Each key of `a`
/// is matched to the first equal key of `b`; reflections whose group is outside
/// 0..n_groups do not count. `sums` is scratch of 6 * n_groups.
#[allow(clippy::too_many_arguments)]
fn correlate<T: Copy + Into<f64>>(
    ka: &[i64],
    va: &[T],
    ga: &[i64],
    kb: &[i64],
    vb: &[T],
    n_groups: usize,
    sums: &mut [f64],
) -> (f64, i32) {
    sums.fill(0.0);
    for r in 0..ka.len() {
        let g = ga[r];
        if g < 0 || g as usize >= n_groups {
            continue;
        }
        let key = ka[r];
        let at = kb.partition_point(|&k| k < key);
        if at < kb.len() && kb[at] == key {
            let (x, y): (f64, f64) = (va[r].into(), vb[at].into());
            let s = &mut sums[6 * g as usize..6 * g as usize + 6];
            s[0] += x * y;
            s[1] += x;
            s[2] += y;
            s[3] += x * x;
            s[4] += y * y;
            s[5] += 1.0;
        }
    }
    let (mut total, mut shared) = (0.0f64, 0.0f64);
    for s in sums.chunks_exact(6) {
        let count = s[5];
        let safe = count.max(1.0);
        let t1 = s[3] - s[1] * s[1] / safe;
        let t2 = s[4] - s[2] * s[2] / safe;
        if count >= 2.0 && t1 > SPREAD * s[3] && t2 > SPREAD * s[4] {
            total += (s[0] - s[1] * s[2] / safe) / (t1 * t2).sqrt();
        }
        shared += count;
    }
    (total / n_groups as f64, shared as i32)
}

/// The run `lo..hi` of crystal `i`, checked against both sides' lengths.
fn run_of(off: &[i64], i: usize, ta: usize, tb: usize) -> PyResult<(usize, usize)> {
    let (lo, hi) = (off[i], off[i + 1]);
    if lo < 0 || hi < lo || hi as usize > ta.min(tb) {
        return Err(PyValueError::new_err(format!(
            "offsets[{i}..{}] = {lo}..{hi} is not a run of {ta} and {tb} rows",
            i + 1
        )));
    }
    Ok((lo as usize, hi as usize))
}

macro_rules! pair_cc_impl {
    ($name:ident, $t:ty) => {
        /// cc (n, C) and novl (n, C) of every crystal against its C partners.
        #[pyfunction]
        #[pyo3(signature = (offsets, keys_a, vals_a, groups_a, keys_b, vals_b, partners, n_groups, n_threads=1))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            offsets: PyReadonlyArray1<'py, i64>,
            keys_a: PyReadonlyArray1<'py, i64>,
            vals_a: PyReadonlyArray1<'py, $t>,
            groups_a: PyReadonlyArray1<'py, i64>,
            keys_b: PyReadonlyArray1<'py, i64>,
            vals_b: PyReadonlyArray1<'py, $t>,
            partners: PyReadonlyArray2<'py, i64>,
            n_groups: usize,
            n_threads: usize,
        ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
            let (n, c) = (partners.as_array().nrows(), partners.as_array().ncols());
            let off = offsets.as_slice()?;
            let (ka, va, ga) = (keys_a.as_slice()?, vals_a.as_slice()?, groups_a.as_slice()?);
            let (kb, vb) = (keys_b.as_slice()?, vals_b.as_slice()?);
            let p = partners.as_slice()?;
            if off.len() != n + 1 || va.len() != ka.len() || ga.len() != ka.len() || vb.len() != kb.len() {
                return Err(PyValueError::new_err(
                    "offsets (n + 1,), keys_a, vals_a, groups_a of one length, keys_b, vals_b of one length, partners (n, C)",
                ));
            }
            let mut runs = Vec::with_capacity(n);
            for i in 0..n {
                runs.push(run_of(off, i, ka.len(), kb.len())?);
            }
            if let Some(bad) = p.iter().find(|&&j| j < 0 || j as usize >= n) {
                return Err(PyValueError::new_err(format!("partner {bad} is not a crystal of 0..{n}")));
            }
            let mut cc = vec![0.0 as $t; n * c];
            let mut novl = vec![0i32; n * c];
            if n_groups > 0 && n * c > 0 {
                let runs = &runs;
                py.detach(|| {
                    in_pool(n_threads, || {
                        cc.par_iter_mut()
                            .zip(novl.par_iter_mut())
                            .enumerate()
                            .for_each_init(
                                || vec![0.0f64; 6 * n_groups],
                                |sums, (pair, (cc_out, n_out))| {
                                    let (a0, a1) = runs[pair / c];
                                    let (b0, b1) = runs[p[pair] as usize];
                                    let (value, shared) = correlate(
                                        &ka[a0..a1],
                                        &va[a0..a1],
                                        &ga[a0..a1],
                                        &kb[b0..b1],
                                        &vb[b0..b1],
                                        n_groups,
                                        sums,
                                    );
                                    *cc_out = value as $t;
                                    *n_out = shared;
                                },
                            )
                    })
                })?;
            }
            Ok((
                PyArray1::from_vec(py, cc).reshape([n, c])?.into_any(),
                PyArray1::from_vec(py, novl).reshape([n, c])?.into_any(),
            ))
        }
    };
}

pair_cc_impl!(pair_cc_f32, f32);
pair_cc_impl!(pair_cc_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pair_cc_f32, m)?)?;
    m.add_function(wrap_pyfunction!(pair_cc_f64, m)?)?;
    Ok(())
}
