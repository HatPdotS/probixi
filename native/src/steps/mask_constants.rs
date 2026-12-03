//! mask_constants: the peak finder's constants of one mask (probixi/steps/mask_constants).
//!
//! Two kernels, each for float32 and float64 outputs and for a bool mask or a
//! mask of real weights in the output dtype (`_w`):
//!
//! - `mask_correlate_{f32,f64}[_w](mask (H, W), weights (kh, kw), reflect,
//!   floor=None)` -> (H, W): `out[r, c] = Σ_ab w[a, b] m[r + a - kh/2, c + b - kw/2]`,
//!   the taps in row-major order as the torch reference adds them; `m` is zero
//!   outside the frame, or with `reflect` mirrored without repeating the edge
//!   (period 2(n - 1); a single row or column repeats). Then `max(out, floor)`.
//!   smooth_den is the smoothing kernel reflected with floor 1e-12; each mf_den
//!   is `u²` zero-padded without a floor.
//! - `mask_annulus_{f32,f64}[_w](mask (H, W), inner, outer)` -> (H, W): the
//!   count of valid pixels with `inner < |offset|_inf <= outer`, zero outside,
//!   at least 1: separable box sums (rows, then columns) as the reference's.
//!   An inner radius below 1 cuts no hole; an outer radius below 1 is the pixel.
//!
//! One task per output row; each worker keeps one padded source row.

use std::ops::{Add, AddAssign, Mul, Sub};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

/// The output dtypes.
pub(crate) trait Real:
    Copy + Send + Sync + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + AddAssign
{
    const ZERO: Self;
    fn of(v: f64) -> Self;
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    fn of(v: f64) -> f32 {
        v as f32
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    fn of(v: f64) -> f64 {
        v
    }
}

/// A mask element as a weight in the output dtype: bool as 0 or 1, a real as itself.
pub(crate) trait MaskValue<T>: Copy + Send + Sync {
    fn value(self) -> T;
}

impl<T: Real> MaskValue<T> for bool {
    fn value(self) -> T {
        if self {
            T::of(1.0)
        } else {
            T::ZERO
        }
    }
}

impl MaskValue<f32> for f32 {
    fn value(self) -> f32 {
        self
    }
}

impl MaskValue<f64> for f64 {
    fn value(self) -> f64 {
        self
    }
}

/// Source index of position `i` (may be outside 0..n) reflected at both ends.
fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let j = i.rem_euclid(period);
    (if j >= n as isize { period - j } else { j }) as usize
}

/// Clamp from below as torch's clamp_min: NaN passes through.
fn floor_at<T: Real>(o: &mut [T], floor: Option<T>) {
    if let Some(f) = floor {
        for v in o.iter_mut() {
            if *v < f {
                *v = f;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn correlate<T: Real, M: MaskValue<T>>(
    m: &[M],
    h: usize,
    w: usize,
    k: &[T],
    kh: usize,
    kw: usize,
    reflect_pad: bool,
    floor: Option<T>,
    out: &mut [T],
) {
    let (ph, pw) = ((kh / 2) as isize, (kw / 2) as isize);
    out.par_chunks_mut(w).enumerate().for_each_init(
        || vec![T::ZERO; w + kw - 1],
        |buf, (y, o)| {
            o.iter_mut().for_each(|v| *v = T::ZERO);
            for a in 0..kh {
                let yy = y as isize + a as isize - ph;
                let src = if reflect_pad {
                    reflect(yy, h)
                } else if yy >= 0 && (yy as usize) < h {
                    yy as usize
                } else {
                    continue; // a row of zeros adds nothing
                };
                let row = &m[src * w..(src + 1) * w];
                // buf[c] holds column c - pw of the padded row
                for (c, v) in buf.iter_mut().enumerate() {
                    let xx = c as isize - pw;
                    *v = if reflect_pad {
                        row[reflect(xx, w)].value()
                    } else if xx >= 0 && (xx as usize) < w {
                        row[xx as usize].value()
                    } else {
                        T::ZERO
                    };
                }
                for b in 0..kw {
                    let wt = k[a * kw + b];
                    for (oo, &v) in o.iter_mut().zip(&buf[b..b + w]) {
                        *oo += wt * v;
                    }
                }
            }
            floor_at(o, floor);
        },
    );
}

/// Box sums of radius r down the rows (zero outside), the offsets -r..=r in order.
fn box_rows<T: Real, M: MaskValue<T>>(m: &[M], h: usize, w: usize, r: usize, out: &mut [T]) {
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        o.iter_mut().for_each(|v| *v = T::ZERO);
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        for yy in lo..=hi {
            for (oo, &v) in o.iter_mut().zip(&m[yy * w..(yy + 1) * w]) {
                *oo += v.value();
            }
        }
    });
}

/// The box sum of radius r at column x of the row `t` (zero outside), the offsets -r..=r in order.
fn box_cols<T: Real>(t: &[T], w: usize, r: usize, x: usize) -> T {
    let lo = x.saturating_sub(r);
    let hi = (x + r).min(w - 1);
    let mut s = T::ZERO;
    for v in &t[lo..=hi] {
        s += *v;
    }
    s
}

fn annulus<T: Real, M: MaskValue<T>>(m: &[M], h: usize, w: usize, inner: i64, outer: i64, out: &mut [T]) {
    let ro = outer.max(0) as usize;
    let hole = inner >= 1;
    let ri = inner.max(0) as usize;
    let mut vo = vec![T::ZERO; h * w];
    box_rows(m, h, w, ro, &mut vo);
    let vi = if hole {
        let mut v = vec![T::ZERO; h * w];
        box_rows(m, h, w, ri, &mut v);
        v
    } else {
        Vec::new()
    };
    let one = T::of(1.0);
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        let to = &vo[y * w..(y + 1) * w];
        let ti = if hole { &vi[y * w..(y + 1) * w] } else { to };
        for (x, oo) in o.iter_mut().enumerate() {
            let mut c = box_cols(to, w, ro, x);
            if hole {
                c = c - box_cols(ti, w, ri, x);
            }
            // clamp_min as torch: NaN passes through
            *oo = if c < one { one } else { c };
        }
    });
}

macro_rules! correlate_impl {
    ($name:ident, $t:ty, $m:ty) => {
        /// The mask correlated with `weights` (odd sizes), zero-padded or reflected, floored.
        #[pyfunction]
        #[pyo3(signature = (mask, weights, reflect, floor=None, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            mask: PyReadonlyArray2<'py, $m>,
            weights: PyReadonlyArray2<'py, $t>,
            reflect: bool,
            floor: Option<f64>,
            n_threads: usize,
        ) -> PyResult<Bound<'py, PyAny>> {
            let (h, w) = mask.as_array().dim();
            let (kh, kw) = weights.as_array().dim();
            if kh % 2 != 1 || kw % 2 != 1 {
                return Err(PyValueError::new_err("weights (kh, kw) with kh, kw odd"));
            }
            let mut out = vec![0.0 as $t; h * w];
            if h > 0 && w > 0 {
                let m = mask.as_slice()?;
                let k = weights.as_slice()?;
                let fl = floor.map(<$t as Real>::of);
                py.detach(|| in_pool(n_threads, || correlate(m, h, w, k, kh, kw, reflect, fl, &mut out)))?;
            }
            Ok(PyArray1::from_vec(py, out).reshape([h, w])?.into_any())
        }
    };
}

macro_rules! annulus_impl {
    ($name:ident, $t:ty, $m:ty) => {
        /// Valid pixels in the box annulus inner < |offset|_inf <= outer, at least 1.
        #[pyfunction]
        #[pyo3(signature = (mask, inner, outer, n_threads=1))]
        fn $name<'py>(
            py: Python<'py>,
            mask: PyReadonlyArray2<'py, $m>,
            inner: i64,
            outer: i64,
            n_threads: usize,
        ) -> PyResult<Bound<'py, PyAny>> {
            let (h, w) = mask.as_array().dim();
            let mut out = vec![0.0 as $t; h * w];
            if h > 0 && w > 0 {
                let m = mask.as_slice()?;
                py.detach(|| in_pool(n_threads, || annulus(m, h, w, inner, outer, &mut out)))?;
            }
            Ok(PyArray1::from_vec(py, out).reshape([h, w])?.into_any())
        }
    };
}

correlate_impl!(mask_correlate_f32, f32, bool);
correlate_impl!(mask_correlate_f32_w, f32, f32);
correlate_impl!(mask_correlate_f64, f64, bool);
correlate_impl!(mask_correlate_f64_w, f64, f64);
annulus_impl!(mask_annulus_f32, f32, bool);
annulus_impl!(mask_annulus_f32_w, f32, f32);
annulus_impl!(mask_annulus_f64, f64, bool);
annulus_impl!(mask_annulus_f64_w, f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mask_correlate_f32, m)?)?;
    m.add_function(wrap_pyfunction!(mask_correlate_f32_w, m)?)?;
    m.add_function(wrap_pyfunction!(mask_correlate_f64, m)?)?;
    m.add_function(wrap_pyfunction!(mask_correlate_f64_w, m)?)?;
    m.add_function(wrap_pyfunction!(mask_annulus_f32, m)?)?;
    m.add_function(wrap_pyfunction!(mask_annulus_f32_w, m)?)?;
    m.add_function(wrap_pyfunction!(mask_annulus_f64, m)?)?;
    m.add_function(wrap_pyfunction!(mask_annulus_f64_w, m)?)?;
    Ok(())
}
