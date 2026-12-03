//! frame_background: each frame's background under the file's radial model
//! (probixi/steps/frame_background).
//!
//! `frame_background_f32` and `frame_background_f64` compute in the dtype of
//! their inputs, like the torch reference: x (B, P); s, read, cap, weight (P,);
//! bins (P,) i64; valid (P,) u8; good (n_bins,) u8; ring_info, reference
//! profile (n_bins,) -> mean, var (B, P), profile (B, n_bins), level, sigma (B,).
//!
//! 1. Ring sums, a (frame, chunk of pixels) per task into its own partial sums,
//!    added up per frame in chunk order: the seed `sum x keep / sum s keep`,
//!    then `frame_steps` Fisher steps.
//! 2. Per frame: the level and the profile with the reference shape on the
//!    rings that are not good.
//! 3. Per (frame, row): the prior (into `mean`), `var`, the clipped masked
//!    residual (scratch) and the row's photon sum.
//! 4. Per (frame, row): the residual's sums down the rows over the outer and
//!    the inner box, then along the columns (offset -R to R, zero outside the
//!    frame), the annulus mean against the mask's annulus count (the same two
//!    passes over the mask), `mean += weight ell`.
//!
//! Every per-pixel term uses the reference's operations in its order (no fused
//! multiply-adds); sums are kept in f64 and rounded to the dtype once.
//! Pixels whose ring id is outside [0, n_bins) belong to no ring and get a
//! profile of 0 (the reference raises on them).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::ops::{Add, Div, Mul, Sub};

use crate::in_pool;

/// chunks of a frame's pixels in the ring sums: at most this many
const MAX_CHUNKS: usize = 64;
/// and at least this many pixels each
const MIN_CHUNK: usize = 1 << 16;
/// partial ring sums (frames x chunks x rings) at most, one chunk per frame at least
const MAX_PARTIAL: usize = 1 << 22;

pub(crate) trait Real:
    Copy
    + Send
    + Sync
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + 'static
{
    fn of(v: f64) -> Self;
    fn wide(self) -> f64;
    fn ln_(self) -> Self;
    fn sqrt_(self) -> Self;
    fn nan(self) -> bool;
}

impl Real for f32 {
    fn of(v: f64) -> f32 {
        v as f32
    }
    fn wide(self) -> f64 {
        self as f64
    }
    fn ln_(self) -> f32 {
        self.ln()
    }
    fn sqrt_(self) -> f32 {
        self.sqrt()
    }
    fn nan(self) -> bool {
        self.is_nan()
    }
}

impl Real for f64 {
    fn of(v: f64) -> f64 {
        v
    }
    fn wide(self) -> f64 {
        self
    }
    fn ln_(self) -> f64 {
        self.ln()
    }
    fn sqrt_(self) -> f64 {
        self.sqrt()
    }
    fn nan(self) -> bool {
        self.is_nan()
    }
}

/// torch.clamp_min: NaN passes
#[inline]
fn cmin<T: Real>(v: T, lo: T) -> T {
    if v < lo {
        lo
    } else {
        v
    }
}

/// radial_frame.deviance_z, operation by operation
#[inline]
fn deviance<T: Real>(x: T, mean: T, read: T, g: T) -> T {
    let zero = T::of(0.0);
    let off = read / g;
    let lam = cmin((mean + off) / g, T::of(1e-6));
    let n = cmin((x + off) / g, zero);
    let t = (if n > zero { n * (n / lam).ln_() } else { zero }) - (n - lam);
    let dl = n - lam;
    let sign = if dl > zero {
        T::of(1.0)
    } else if dl < zero {
        T::of(-1.0)
    } else {
        zero
    };
    sign * (T::of(2.0) * cmin(t, zero)).sqrt_()
}

struct Model<'a, T> {
    x: &'a [T],
    s: &'a [T],
    read: &'a [T],
    cap: &'a [T],
    weight: &'a [T],
    bins: &'a [i64],
    valid: &'a [u8],
    good: &'a [u8],
    info: &'a [T],
    reference: &'a [T],
    gain: f64,
    b: usize,
    p: usize,
    h: usize,
    w: usize,
    nb: usize,
    steps: usize,
    huber_k: T,
    clip_k: T,
    inner: usize,
    outer: usize,
}

struct Outputs<T> {
    mean: Vec<T>,
    var: Vec<T>,
    profile: Vec<T>,
    level: Vec<T>,
    sigma: Vec<T>,
}

impl<'a, T: Real> Model<'a, T> {
    #[inline]
    fn ring(&self, i: usize) -> Option<usize> {
        let bi = self.bins[i];
        if bi >= 0 && (bi as usize) < self.nb {
            Some(bi as usize)
        } else {
            None
        }
    }

    #[inline]
    fn valid(&self, i: usize) -> T {
        T::of(if self.valid[i] != 0 { 1.0 } else { 0.0 })
    }

    /// Per frame and ring, the two sums of one pass, rounded to T: the seed's
    /// (`prof` None) or a Fisher step's under `prof` (B, nb).
    fn ring_sums(&self, prof: Option<&[T]>) -> (Vec<T>, Vec<T>) {
        let (b, p, nb) = (self.b, self.p, self.nb);
        let zero = T::of(0.0);
        let mut s0 = vec![zero; b * nb];
        let mut s1 = vec![zero; b * nb];
        if nb == 0 || p == 0 {
            return (s0, s1);
        }
        let k = p
            .div_ceil(MIN_CHUNK)
            .clamp(1, MAX_CHUNKS)
            .min((MAX_PARTIAL / (b * nb).max(1)).max(1));
        let chunk = p.div_ceil(k);
        let mut part = vec![0f64; b * k * 2 * nb];
        part.par_chunks_mut(2 * nb).enumerate().for_each(|(task, acc)| {
            let (f, c) = (task / k, task % k);
            let (lo, hi) = ((c * chunk).min(p), ((c + 1) * chunk).min(p));
            let xf = &self.x[f * p..(f + 1) * p];
            let (a0, a1) = acc.split_at_mut(nb);
            let one = T::of(1.0);
            match prof {
                None => {
                    for i in lo..hi {
                        if let Some(r) = self.ring(i) {
                            let keep = self.valid(i) * (if xf[i] < self.cap[i] { one } else { zero });
                            a0[r] += (xf[i] * keep).wide();
                            a1[r] += (self.s[i] * keep).wide();
                        }
                    }
                }
                Some(pr) => {
                    let pf = &pr[f * nb..(f + 1) * nb];
                    let g = T::of(self.gain);
                    let kk = self.huber_k;
                    for i in lo..hi {
                        if let Some(r) = self.ring(i) {
                            let (x, s, read) = (xf[i], self.s[i], self.read[i]);
                            let mean = s * pf[r];
                            let var = cmin(read + g * cmin(mean, zero), T::of(1e-12));
                            let d = deviance(x, mean, read, g);
                            let wgt = self.valid(i) * (if d > kk { kk / cmin(d, T::of(1e-12)) } else { one });
                            let ws = wgt * s;
                            a0[r] += (ws * (x - mean) / var).wide();
                            a1[r] += (ws * s / var).wide();
                        }
                    }
                }
            }
        });
        s0.par_chunks_mut(nb)
            .zip(s1.par_chunks_mut(nb))
            .enumerate()
            .for_each(|(f, (o0, o1))| {
                for j in 0..nb {
                    let (mut a, mut c) = (0f64, 0f64);
                    for q in 0..k {
                        let at = (f * k + q) * 2 * nb + j;
                        a += part[at];
                        c += part[at + nb];
                    }
                    o0[j] = T::of(a);
                    o1[j] = T::of(c);
                }
            });
        (s0, s1)
    }

    /// The sums of `src` (H, W) down the rows over the outer and the inner box
    /// at row `y`, in order of offset, zero outside the frame.
    fn down(&self, src: &[T], y: usize, vo: &mut [T], vi: &mut [T]) {
        let zero = T::of(0.0);
        let (h, w) = (self.h as isize, self.w);
        let (ro, ri) = (self.outer as isize, self.inner as isize);
        let r = ro.max(ri);
        vo.fill(zero);
        vi.fill(zero);
        for d in -r..=r {
            let yy = y as isize + d;
            if yy < 0 || yy >= h {
                continue;
            }
            let row = &src[yy as usize * w..(yy as usize + 1) * w];
            if d.abs() <= ro {
                for c in 0..w {
                    vo[c] = vo[c] + row[c];
                }
            }
            if d.abs() <= ri {
                for c in 0..w {
                    vi[c] = vi[c] + row[c];
                }
            }
        }
    }

    /// The annulus sum at column `c` of one row's down-sums: along the columns
    /// over the outer box minus over the inner box, in order of offset.
    #[inline]
    fn across(&self, vo: &[T], vi: &[T], c: usize) -> T {
        let zero = T::of(0.0);
        let w = self.w as isize;
        let (ro, ri) = (self.outer as isize, self.inner as isize);
        let (mut so, mut si) = (zero, zero);
        for d in -ro..=ro {
            let cc = c as isize + d;
            if cc >= 0 && cc < w {
                so = so + vo[cc as usize];
            }
        }
        for d in -ri..=ri {
            let cc = c as isize + d;
            if cc >= 0 && cc < w {
                si = si + vi[cc as usize];
            }
        }
        so - si
    }

    fn run(&self) -> Outputs<T> {
        let (b, p, h, w, nb) = (self.b, self.p, self.h, self.w, self.nb);
        let zero = T::of(0.0);
        let g = T::of(self.gain);
        let mut out = Outputs {
            mean: vec![zero; b * p],
            var: vec![zero; b * p],
            profile: vec![zero; b * nb],
            level: vec![zero; b],
            sigma: vec![zero; b],
        };
        if b == 0 {
            return out;
        }

        // 1. the ring profile: the clipped ring mean, then Fisher steps
        let (a, c) = self.ring_sums(None);
        let mut prof: Vec<T> = a.iter().zip(&c).map(|(&a, &c)| a / cmin(c, T::of(1e-12))).collect();
        for _ in 0..self.steps {
            let (num, den) = self.ring_sums(Some(&prof));
            for j in 0..b * nb {
                let step = if den[j] > zero { num[j] / cmin(den[j], T::of(1e-30)) } else { zero };
                prof[j] = prof[j] + step;
            }
        }

        // 2. the level, and the reference shape on the rings that are not good
        for f in 0..b {
            let pf = &prof[f * nb..(f + 1) * nb];
            let (mut num, mut den) = (0f64, 0f64);
            for j in 0..nb {
                let info = self.info[j] * T::of(if self.good[j] != 0 { 1.0 } else { 0.0 });
                num += (pf[j] * info).wide();
                den += (self.reference[j] * info).wide();
            }
            let level = T::of(num) / cmin(T::of(den), T::of(1e-30));
            out.level[f] = level;
            for j in 0..nb {
                out.profile[f * nb + j] = if self.good[j] != 0 { pf[j] } else { self.reference[j] * level };
            }
        }
        if p == 0 {
            // no pixels, no photons
            return out;
        }

        // 3. the prior, its variance, the clipped masked residual and the photons per row
        let mut clip = vec![zero; b * p];
        let mut rows = vec![0f64; b * h];
        let profile = &out.profile;
        out.mean
            .par_chunks_mut(w)
            .zip(out.var.par_chunks_mut(w))
            .zip(clip.par_chunks_mut(w))
            .zip(rows.par_iter_mut())
            .enumerate()
            .for_each(|(r, (((mrow, vrow), crow), photons))| {
                let (f, y) = (r / h, r % h);
                let pf = &profile[f * nb..(f + 1) * nb];
                let xr = &self.x[f * p + y * w..f * p + (y + 1) * w];
                let mut acc = 0f64;
                for c in 0..w {
                    let i = y * w + c;
                    let prior = self.s[i] * self.ring(i).map_or(zero, |j| pf[j]);
                    let var = cmin(self.read[i] + g * cmin(prior, zero), T::of(1e-12));
                    mrow[c] = prior;
                    vrow[c] = var;
                    let e = xr[c] - prior;
                    let lim = self.clip_k * var.sqrt_();
                    // torch.minimum: NaN in either gives NaN
                    let clipped = if e > lim || lim.nan() { lim } else { e };
                    let vf = self.valid(i);
                    crow[c] = clipped * vf;
                    acc += (prior * vf).wide();
                }
                *photons = acc;
            });

        // 4. the local evidence: the annulus mean of the clipped residual
        let mask: Vec<T> = (0..p).map(|i| self.valid(i)).collect();
        let mut count = vec![zero; p];
        count
            .par_chunks_mut(w)
            .enumerate()
            .for_each_init(
                || vec![zero; 2 * w],
                |buf, (y, row)| {
                    let (vo, vi) = buf.split_at_mut(w);
                    self.down(&mask, y, vo, vi);
                    for c in 0..w {
                        let n = self.across(vo, vi, c);
                        row[c] = if n < T::of(1.0) { T::of(1.0) } else { n };
                    }
                },
            );
        out.mean
            .par_chunks_mut(w)
            .enumerate()
            .for_each_init(
                || vec![zero; 2 * w],
                |buf, (r, mrow)| {
                    let (f, y) = (r / h, r % h);
                    let (vo, vi) = buf.split_at_mut(w);
                    self.down(&clip[f * p..(f + 1) * p], y, vo, vi);
                    for c in 0..w {
                        let i = y * w + c;
                        let ell = self.across(vo, vi, c) / count[i];
                        mrow[c] = mrow[c] + self.weight[i] * ell;
                    }
                },
            );

        // 5. the level's Poisson uncertainty
        for f in 0..b {
            let total: f64 = rows[f * h..(f + 1) * h].iter().sum();
            let photons = if self.gain > 0.0 { T::of(total) / g } else { zero };
            out.sigma[f] = if photons > zero {
                out.level[f] / cmin(photons, T::of(1e-30)).sqrt_()
            } else {
                zero
            };
        }
        out
    }
}

type Arrays<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

macro_rules! frame_background_impl {
    ($name:ident, $t:ty) => {
        /// The frame models of a stack of frames under one file model; see the module docs.
        #[pyfunction]
        #[pyo3(signature = (x, s, read, cap, weight, bins, valid, good, ring_info, reference_profile,
                            gain, n_bins, height, width, frame_steps, huber_k, clip_k, inner, outer,
                            n_threads=1))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            x: PyReadonlyArray2<'py, $t>,
            s: PyReadonlyArray1<'py, $t>,
            read: PyReadonlyArray1<'py, $t>,
            cap: PyReadonlyArray1<'py, $t>,
            weight: PyReadonlyArray1<'py, $t>,
            bins: PyReadonlyArray1<'py, i64>,
            valid: PyReadonlyArray1<'py, u8>,
            good: PyReadonlyArray1<'py, u8>,
            ring_info: PyReadonlyArray1<'py, $t>,
            reference_profile: PyReadonlyArray1<'py, $t>,
            gain: f64,
            n_bins: usize,
            height: usize,
            width: usize,
            frame_steps: usize,
            huber_k: f64,
            clip_k: f64,
            inner: usize,
            outer: usize,
            n_threads: usize,
        ) -> PyResult<Arrays<'py>> {
            let (b, p) = {
                let a = x.as_array();
                (a.nrows(), a.ncols())
            };
            if height * width != p {
                return Err(PyValueError::new_err("x must be (B, height * width)"));
            }
            let per_pixel = [
                s.as_array().len(),
                read.as_array().len(),
                cap.as_array().len(),
                weight.as_array().len(),
                bins.as_array().len(),
                valid.as_array().len(),
            ];
            if per_pixel.iter().any(|&n| n != p) {
                return Err(PyValueError::new_err("s, read, cap, weight, bins, valid must be (P,)"));
            }
            let per_ring = [good.as_array().len(), ring_info.as_array().len(), reference_profile.as_array().len()];
            if per_ring.iter().any(|&n| n != n_bins) {
                return Err(PyValueError::new_err("good, ring_info, reference_profile must be (n_bins,)"));
            }
            let model = Model {
                x: x.as_slice()?,
                s: s.as_slice()?,
                read: read.as_slice()?,
                cap: cap.as_slice()?,
                weight: weight.as_slice()?,
                bins: bins.as_slice()?,
                valid: valid.as_slice()?,
                good: good.as_slice()?,
                info: ring_info.as_slice()?,
                reference: reference_profile.as_slice()?,
                gain,
                b,
                p,
                h: height,
                w: width,
                nb: n_bins,
                steps: frame_steps,
                huber_k: <$t>::of(huber_k),
                clip_k: <$t>::of(clip_k),
                inner,
                outer,
            };
            let out = py.detach(|| in_pool(n_threads, || model.run()))?;
            Ok((
                PyArray1::from_vec(py, out.mean).reshape([b, p])?.into_any(),
                PyArray1::from_vec(py, out.var).reshape([b, p])?.into_any(),
                PyArray1::from_vec(py, out.profile).reshape([b, n_bins])?.into_any(),
                PyArray1::from_vec(py, out.level).into_any(),
                PyArray1::from_vec(py, out.sigma).into_any(),
            ))
        }
    };
}

frame_background_impl!(frame_background_f32, f32);
frame_background_impl!(frame_background_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(frame_background_f32, m)?)?;
    m.add_function(wrap_pyfunction!(frame_background_f64, m)?)?;
    Ok(())
}
