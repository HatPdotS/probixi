//! select_seed_peaks: the peaks of one frame that seed its orientations
//! (probixi/steps/select_seed_peaks).
//!
//! `select_seed_peaks_bright_{f32,f64}(intensities (N,), cap)`: the `cap`
//! brightest; `select_seed_peaks_near_{f32,f64}(q (N, 3), cap)`: the `cap` of
//! lowest `(x*x + y*y) + z*z`, computed in the dtype of q. Each returns
//! `(index (K,) i64, capped)`: with `0 < cap < N` the chosen peaks best first
//! (`capped` true), else every peak in its own order.
//!
//! The order is the reference's: an i64 key per peak (the float's bits made
//! monotonic, -0.0 as +0.0, NaN above +inf; negated for the nearest), larger
//! first, equal keys in index order. Keys and the pairs (key, index) are unique,
//! so the unstable selection and sort below are exact.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

fn ordered_f32(v: f32) -> i64 {
    if v.is_nan() {
        return i64::MAX;
    }
    let v = if v == 0.0 { 0.0f32 } else { v };
    let b = v.to_bits() as i32;
    (if b < 0 { b ^ 0x7FFF_FFFF } else { b }) as i64
}

fn ordered_f64(v: f64) -> i64 {
    if v.is_nan() {
        return i64::MAX;
    }
    let v = if v == 0.0 { 0.0f64 } else { v };
    let b = v.to_bits() as i64;
    if b < 0 {
        b ^ 0x7FFF_FFFF_FFFF_FFFF
    } else {
        b
    }
}

/// The indices of the `cap` largest keys (0 < cap < keys.len()), largest
/// first, equal keys in index order.
fn top(keys: Vec<i64>, cap: usize) -> Vec<i64> {
    // (!key, index) ascending is key descending, index ascending
    let mut pairs: Vec<(i64, u64)> = keys.into_par_iter().enumerate().map(|(i, k)| (!k, i as u64)).collect();
    pairs.select_nth_unstable(cap - 1);
    pairs.truncate(cap);
    pairs.par_sort_unstable();
    pairs.into_iter().map(|(_, i)| i as i64).collect()
}

/// Every peak in its own order, or the `cap` best by `key`.
fn choose(n: usize, cap: i64, n_threads: usize, key: impl Fn(usize) -> i64 + Sync) -> PyResult<(Vec<i64>, bool)> {
    if cap <= 0 || (cap as u64) >= n as u64 {
        return Ok(((0..n as i64).collect(), false));
    }
    let cap = cap as usize;
    in_pool(n_threads, || {
        let keys: Vec<i64> = (0..n).into_par_iter().map(&key).collect();
        (top(keys, cap), true)
    })
}

macro_rules! select_impl {
    ($bright:ident, $near:ident, $t:ty, $ordered:ident) => {
        /// The `cap` brightest peaks, brightest first, or every peak.
        #[pyfunction]
        #[pyo3(signature = (intensities, cap, n_threads=1))]
        fn $bright<'py>(
            py: Python<'py>,
            intensities: PyReadonlyArray1<'py, $t>,
            cap: i64,
            n_threads: usize,
        ) -> PyResult<(Bound<'py, PyArray1<i64>>, bool)> {
            let v = intensities.as_slice()?;
            let (index, capped) = py.detach(|| choose(v.len(), cap, n_threads, |i| $ordered(v[i])))?;
            Ok((PyArray1::from_vec(py, index), capped))
        }

        /// The `cap` peaks of lowest |q|, nearest first, or every peak.
        #[pyfunction]
        #[pyo3(signature = (q, cap, n_threads=1))]
        fn $near<'py>(
            py: Python<'py>,
            q: PyReadonlyArray2<'py, $t>,
            cap: i64,
            n_threads: usize,
        ) -> PyResult<(Bound<'py, PyArray1<i64>>, bool)> {
            let n = q.as_array().nrows();
            if q.as_array().ncols() != 3 {
                return Err(PyValueError::new_err("q (N, 3)"));
            }
            let s = q.as_slice()?;
            let (index, capped) = py.detach(|| {
                choose(n, cap, n_threads, |i| {
                    let (x, y, z) = (s[3 * i], s[3 * i + 1], s[3 * i + 2]);
                    // (x*x + y*y) + z*z, each operation rounded (Rust never fuses)
                    !$ordered(x * x + y * y + z * z)
                })
            })?;
            Ok((PyArray1::from_vec(py, index), capped))
        }
    };
}

select_impl!(select_seed_peaks_bright_f32, select_seed_peaks_near_f32, f32, ordered_f32);
select_impl!(select_seed_peaks_bright_f64, select_seed_peaks_near_f64, f64, ordered_f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(select_seed_peaks_bright_f32, m)?)?;
    m.add_function(wrap_pyfunction!(select_seed_peaks_near_f32, m)?)?;
    m.add_function(wrap_pyfunction!(select_seed_peaks_bright_f64, m)?)?;
    m.add_function(wrap_pyfunction!(select_seed_peaks_near_f64, m)?)?;
    Ok(())
}
