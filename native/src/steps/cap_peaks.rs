//! cap_peaks: keep each frame's brightest peaks (probixi/steps/cap_peaks).
//!
//! `cap_peaks_f32` and `cap_peaks_f64` rank in the dtype of the intensities:
//! offsets (F + 1,) i64, key (N,) or None, cap >= 0, and seven fields, each
//! None or its rows' bytes (N, b) u8 -> per field None or the kept rows (M, b)
//! u8, M = the sum over frames of min(N_f, cap). A frame within the cap, and
//! every frame without a key, keeps its first min(N_f, cap) rows in order; a
//! frame over it keeps its `cap` largest keys, largest first, NaN above every
//! number, equal keys (-0.0 and 0.0 among them) in row order.

use std::cmp::Ordering;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// Each frame's (first row, rows), from offsets that start at 0 and never decrease.
fn frames(off: &[i64]) -> PyResult<Vec<(usize, usize)>> {
    if off.is_empty() || off[0] != 0 {
        return Err(PyValueError::new_err("offsets must be (F + 1,) and start at 0"));
    }
    off.windows(2)
        .map(|w| {
            if w[1] < w[0] {
                Err(PyValueError::new_err("offsets must not decrease"))
            } else {
                Ok((w[0] as usize, (w[1] - w[0]) as usize))
            }
        })
        .collect()
}

fn is_nan<T: PartialOrd>(x: &T) -> bool {
    x.partial_cmp(x).is_none()
}

/// Row `a` before row `b`: the larger key first, NaN first of all, then row order.
fn brighter<T: PartialOrd + Copy>(key: &[T], a: usize, b: usize) -> Ordering {
    let (x, y) = (key[a], key[b]);
    match (is_nan(&x), is_nan(&y)) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (true, true) => a.cmp(&b),
        (false, false) => match y.partial_cmp(&x) {
            Some(Ordering::Equal) | None => a.cmp(&b),
            Some(o) => o,
        },
    }
}

/// The rows one frame keeps, in output order, into `dst` (min(n, cap) slots).
fn select<T: PartialOrd + Copy>(key: Option<&[T]>, start: usize, n: usize, cap: usize, dst: &mut [usize]) {
    match key {
        Some(k) if n > cap => {
            if cap == 0 {
                return;
            }
            let mut rows: Vec<usize> = (start..start + n).collect();
            let order = |a: &usize, b: &usize| brighter(k, *a, *b);
            rows.select_nth_unstable_by(cap - 1, order);
            let head = &mut rows[..cap];
            head.sort_unstable_by(order);
            dst.copy_from_slice(head);
        }
        _ => {
            for (r, d) in dst.iter_mut().enumerate() {
                *d = start + r;
            }
        }
    }
}

/// Copy row `src[r]` of `data` (rows of `b` bytes) to row `r` of `out`.
fn gather(data: &[u8], b: usize, src: &[usize], out: &mut [u8]) {
    if b == 0 {
        return;
    }
    out.par_chunks_mut(b)
        .zip(src.par_iter())
        .with_min_len(256)
        .for_each(|(o, &s)| o.copy_from_slice(&data[s * b..(s + 1) * b]));
}

type Field<'a> = Option<(&'a [u8], usize)>;

fn cap_rows<'py, T: PartialOrd + Copy + Sync>(
    py: Python<'py>,
    fr: &[(usize, usize)],
    key: Option<&[T]>,
    cap: usize,
    fields: &[Field<'_>],
    n_threads: usize,
) -> PyResult<Vec<Option<Bound<'py, PyAny>>>> {
    let kept: Vec<usize> = fr.iter().map(|&(_, n)| n.min(cap)).collect();
    let m: usize = kept.iter().sum();
    let mut src = vec![0usize; m];
    let mut outs: Vec<Vec<u8>> = fields
        .iter()
        .map(|f| f.map_or_else(Vec::new, |(_, b)| vec![0u8; m * b]))
        .collect();
    py.detach(|| {
        in_pool(n_threads, || {
            let mut parts: Vec<(usize, usize, &mut [usize])> = Vec::with_capacity(fr.len());
            let mut rest: &mut [usize] = &mut src;
            for (&(start, n), &k) in fr.iter().zip(kept.iter()) {
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(k);
                parts.push((start, n, head));
                rest = tail;
            }
            parts
                .into_par_iter()
                .for_each(|(start, n, dst)| select(key, start, n, cap, dst));
            for (f, out) in fields.iter().zip(outs.iter_mut()) {
                if let Some((data, b)) = f {
                    gather(data, *b, &src, out);
                }
            }
        })
    })?;
    let mut result = Vec::with_capacity(fields.len());
    for (f, out) in fields.iter().zip(outs) {
        result.push(match f {
            None => None,
            Some((_, b)) => Some(PyArray1::from_vec(py, out).reshape([m, *b])?.into_any()),
        });
    }
    Ok(result)
}

fn field<'a>(a: &'a Option<PyReadonlyArray2<'_, u8>>, total: usize) -> PyResult<Field<'a>> {
    match a {
        None => Ok(None),
        Some(a) => {
            let v = a.as_array();
            if v.nrows() != total {
                return Err(PyValueError::new_err("every field needs one row per peak"));
            }
            Ok(Some((a.as_slice()?, v.ncols())))
        }
    }
}

macro_rules! cap_peaks_impl {
    ($name:ident, $t:ty) => {
        /// Keep each frame's `cap` brightest peaks: the kept rows of each field.
        #[pyfunction]
        #[pyo3(signature = (offsets, key, cap, r0, r1, r2, r3, r4, r5, r6, n_threads=1))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            offsets: PyReadonlyArray1<'py, i64>,
            key: Option<PyReadonlyArray1<'py, $t>>,
            cap: i64,
            r0: Option<PyReadonlyArray2<'py, u8>>,
            r1: Option<PyReadonlyArray2<'py, u8>>,
            r2: Option<PyReadonlyArray2<'py, u8>>,
            r3: Option<PyReadonlyArray2<'py, u8>>,
            r4: Option<PyReadonlyArray2<'py, u8>>,
            r5: Option<PyReadonlyArray2<'py, u8>>,
            r6: Option<PyReadonlyArray2<'py, u8>>,
            n_threads: usize,
        ) -> PyResult<Vec<Option<Bound<'py, PyAny>>>> {
            if cap < 0 {
                return Err(PyValueError::new_err("cap must be >= 0"));
            }
            let fr = frames(offsets.as_slice()?)?;
            let total = fr.last().map_or(0, |&(s, n)| s + n);
            let k: Option<&[$t]> = match &key {
                Some(a) => Some(a.as_slice()?),
                None => None,
            };
            if k.is_some_and(|k| k.len() != total) {
                return Err(PyValueError::new_err("key needs one value per peak"));
            }
            let raw = [&r0, &r1, &r2, &r3, &r4, &r5, &r6];
            let fields = raw
                .iter()
                .map(|a| field(a, total))
                .collect::<PyResult<Vec<Field<'_>>>>()?;
            cap_rows(py, &fr, k, cap as usize, &fields, n_threads)
        }
    };
}

cap_peaks_impl!(cap_peaks_f32, f32);
cap_peaks_impl!(cap_peaks_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cap_peaks_f32, m)?)?;
    m.add_function(wrap_pyfunction!(cap_peaks_f64, m)?)?;
    Ok(())
}
