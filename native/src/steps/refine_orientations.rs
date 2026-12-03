//! refine_orientations: Adam on each candidate's axis-angle rotation with B known
//! (probixi/steps/refine_orientations).
//!
//! `refine_orientations_f32` and `refine_orientations_f64` compute in the dtype of
//! their inputs, like the torch reference, and sum over peaks in f64. One rayon
//! task per candidate; the gradient is analytic (the Triton kernel's); the hkl and
//! inliers are assigned from the candidate, again every `reassign_every` steps
//! (never if it is not positive), and from the result.
//!
//! Inputs: a (C, 9) candidates, a_offsets (F + 1,) i64, q (N, 3) peaks, q_offsets
//! (F + 1,) i64, weights (N,) or None. Outputs, in order: A (C, 3, 3), rmsd (C,),
//! n_indexed (C,) i64, soft_score (C,), indexed (P,) bool and hkl (P, 3) i64 with
//! P = sum over frames of K_f N_f (each candidate's run of its frame's peaks), and
//! history (F, max_iters): per frame the loss summed over its candidates per step.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

trait Real:
    Copy
    + Send
    + Sync
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    fn of(x: f64) -> Self;
    fn f64(self) -> f64;
    fn sqrt(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn round(self) -> Self;
    fn trunc(self) -> Self;
    fn abs(self) -> Self;
}

macro_rules! real_impl {
    ($t:ty) => {
        impl Real for $t {
            fn of(x: f64) -> Self {
                x as $t
            }
            fn f64(self) -> f64 {
                self as f64
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn sin(self) -> Self {
                <$t>::sin(self)
            }
            fn cos(self) -> Self {
                <$t>::cos(self)
            }
            fn round(self) -> Self {
                <$t>::round(self)
            }
            fn trunc(self) -> Self {
                <$t>::trunc(self)
            }
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
        }
    };
}

real_impl!(f32);
real_impl!(f64);

/// Round half to even, as torch.round and the Triton kernel's nearbyint.
fn rint<T: Real>(x: T) -> T {
    let r = x.round();
    if (x - x.trunc()).abs().f64() == 0.5 {
        T::of(2.0) * (x / T::of(2.0)).round()
    } else {
        r
    }
}

/// Rodrigues R = I + a K + b K^2 of omega = (x, y, z), row-major, with
/// a = sin t / t, b = (1 - cos t) / t^2; also (a, b, t, sin t, cos t, |omega|^2).
fn rotation<T: Real>(x: T, y: T, z: T) -> ([T; 9], [T; 6]) {
    let one = T::of(1.0);
    let norm2 = x * x + y * y + z * z;
    let theta = (if norm2 > T::of(1e-24) { norm2 } else { T::of(1e-24) }).sqrt();
    let (sn, cs) = (theta.sin(), theta.cos());
    let a = sn / theta;
    let b = (one - cs) / (theta * theta);
    (
        [
            one - b * (y * y + z * z),
            b * x * y - a * z,
            b * x * z + a * y,
            b * x * y + a * z,
            one - b * (x * x + z * z),
            b * y * z - a * x,
            b * x * z - a * y,
            b * y * z + a * x,
            one - b * (x * x + y * y),
        ],
        [a, b, theta, sn, cs, norm2],
    )
}

fn matmul<T: Real>(r: &[T; 9], m: &[T; 9]) -> [T; 9] {
    let mut o = [T::of(0.0); 9];
    for i in 0..3 {
        for j in 0..3 {
            o[3 * i + j] = r[3 * i] * m[j] + r[3 * i + 1] * m[3 + j] + r[3 * i + 2] * m[6 + j];
        }
    }
    o
}

/// hkl = round(E^-1 q) through the adjugate of E, and the inliers: |E hkl - q|^2 < tol2.
/// Returns the number of inliers.
fn assign<T: Real>(e: &[T; 9], q: &[T], tol2: T, hkl: &mut [T], inlier: &mut [bool]) -> i64 {
    let c = [
        e[4] * e[8] - e[5] * e[7],
        e[2] * e[7] - e[1] * e[8],
        e[1] * e[5] - e[2] * e[4],
        e[5] * e[6] - e[3] * e[8],
        e[0] * e[8] - e[2] * e[6],
        e[2] * e[3] - e[0] * e[5],
        e[3] * e[7] - e[4] * e[6],
        e[1] * e[6] - e[0] * e[7],
        e[0] * e[4] - e[1] * e[3],
    ];
    let det = e[0] * c[0] + e[1] * c[3] + e[2] * c[6];
    let mut count = 0;
    for (i, m) in inlier.iter_mut().enumerate() {
        let (qx, qy, qz) = (q[3 * i], q[3 * i + 1], q[3 * i + 2]);
        let h = rint((c[0] * qx + c[1] * qy + c[2] * qz) / det);
        let k = rint((c[3] * qx + c[4] * qy + c[5] * qz) / det);
        let l = rint((c[6] * qx + c[7] * qy + c[8] * qz) / det);
        let dx = e[0] * h + e[1] * k + e[2] * l - qx;
        let dy = e[3] * h + e[4] * k + e[5] * l - qy;
        let dz = e[6] * h + e[7] * k + e[8] * l - qz;
        *m = dx * dx + dy * dy + dz * dz < tol2;
        count += *m as i64;
        hkl[3 * i] = h;
        hkl[3 * i + 1] = k;
        hkl[3 * i + 2] = l;
    }
    count
}

/// One candidate's outputs, written in place: its run of pairs, its history row and A.
struct Task<'a, T> {
    b: [T; 9],
    q: &'a [T],
    w: Option<&'a [T]>,
    a_out: &'a mut [T],
    hist: &'a mut [T],
    hk: &'a mut [i64],
    idx: &'a mut [bool],
}

struct Settings<T> {
    tol2: T,
    bc1: Vec<T>,
    bc2: Vec<T>,
    reassign: usize,
    min_indexed: i64,
}

/// Refine one candidate; returns (rmsd, n_indexed, soft_score).
fn refine_one<T: Real>(t: Task<'_, T>, s: &Settings<T>) -> (T, i64, T) {
    let n = t.idx.len();
    let b = t.b;
    let zero = T::of(0.0);
    let weight = |i: usize| t.w.map_or(1.0, |w| w[i].f64());
    let (mut x, mut y, mut z) = (zero, zero, zero);
    let (mut mx, mut my, mut mz) = (zero, zero, zero);
    let (mut vx, mut vy, mut vz) = (zero, zero, zero);
    let mut hkl = vec![zero; 3 * n];
    let mut inlier = vec![false; n];
    let mut count = assign(&b, t.q, s.tol2, &mut hkl, &mut inlier);
    for step in 0..t.hist.len() {
        let (r, [a, bb, theta, sn, cs, norm2]) = rotation(x, y, z);
        let am = matmul(&r, &b);
        if s.reassign > 0 && step > 0 && step % s.reassign == 0 {
            count = assign(&am, t.q, s.tol2, &mut hkl, &mut inlier);
        }
        // sums over the inliers; the gradient's terms without the 1 / per_w
        let (mut sw, mut sl) = (0.0f64, 0.0f64);
        let mut sv = [0.0f64; 3];
        let mut sc = [0.0f64; 3];
        let (mut r1, mut r2) = (0.0f64, 0.0f64);
        for i in 0..n {
            if !inlier[i] {
                continue;
            }
            let wm = T::of(weight(i));
            let (h, k, l) = (hkl[3 * i], hkl[3 * i + 1], hkl[3 * i + 2]);
            let (qx, qy, qz) = (t.q[3 * i], t.q[3 * i + 1], t.q[3 * i + 2]);
            let dx = am[0] * h + am[1] * k + am[2] * l - qx;
            let dy = am[3] * h + am[4] * k + am[5] * l - qy;
            let dz = am[6] * h + am[7] * k + am[8] * l - qz;
            sw += wm.f64();
            sl += ((dx * dx + dy * dy + dz * dz) * wm).f64();
            // gradient of R(omega) @ u, with u = A_anchor @ hkl
            let ux = b[0] * h + b[1] * k + b[2] * l;
            let uy = b[3] * h + b[4] * k + b[5] * l;
            let uz = b[6] * h + b[7] * k + b[8] * l;
            let cx = y * uz - z * uy;
            let cy = z * ux - x * uz;
            let cz = x * uy - y * ux;
            let ddx = y * cz - z * cy;
            let ddy = z * cx - x * cz;
            let ddz = x * cy - y * cx;
            let two_w = T::of(2.0) * wm;
            let (gx, gy, gz) = (two_w * dx, two_w * dy, two_w * dz);
            let go_x = gy * z - gz * y;
            let go_y = gz * x - gx * z;
            let go_z = gx * y - gy * x;
            sv[0] += (uy * gz - uz * gy).f64();
            sv[1] += (uz * gx - ux * gz).f64();
            sv[2] += (ux * gy - uy * gx).f64();
            sc[0] += ((cy * gz - cz * gy) + (uy * go_z - uz * go_y)).f64();
            sc[1] += ((cz * gx - cx * gz) + (uz * go_x - ux * go_z)).f64();
            sc[2] += ((cx * gy - cy * gx) + (ux * go_y - uy * go_x)).f64();
            r1 += (cx * gx + cy * gy + cz * gz).f64();
            r2 += (ddx * gx + ddy * gy + ddz * gz).f64();
        }
        let per_w = T::of(sw.max(1.0));
        let degen = if count < s.min_indexed { T::of(1.0) } else { zero };
        t.hist[step] = T::of(sl) / per_w + degen;
        let adot = (theta * cs - sn) / (theta * theta);
        let bdot = (theta * sn - T::of(2.0) * (T::of(1.0) - cs)) / (theta * theta * theta);
        // chain rule through theta, with d theta / d omega = omega / theta
        let radial = if norm2 > T::of(1e-24) {
            (adot * T::of(r1) + bdot * T::of(r2)) / theta
        } else {
            zero
        };
        let gradx = (a * T::of(sv[0]) + bb * T::of(sc[0]) + x * radial) / per_w;
        let grady = (a * T::of(sv[1]) + bb * T::of(sc[1]) + y * radial) / per_w;
        let gradz = (a * T::of(sv[2]) + bb * T::of(sc[2]) + z * radial) / per_w;
        // Adam with betas (0.9, 0.999) and eps 1e-8
        let (b1, b2, eps) = (T::of(0.1), T::of(0.999), T::of(1e-8));
        mx = mx + (gradx - mx) * b1;
        my = my + (grady - my) * b1;
        mz = mz + (gradz - mz) * b1;
        vx = vx * b2 + gradx * gradx * T::of(0.001);
        vy = vy * b2 + grady * grady * T::of(0.001);
        vz = vz * b2 + gradz * gradz * T::of(0.001);
        let (step_size, bias_sqrt) = (s.bc1[step], s.bc2[step]);
        x = x - step_size * mx / (vx.sqrt() / bias_sqrt + eps);
        y = y - step_size * my / (vy.sqrt() / bias_sqrt + eps);
        z = z - step_size * mz / (vz.sqrt() / bias_sqrt + eps);
    }
    let (r, _) = rotation(x, y, z);
    let am = matmul(&r, &b);
    let count = assign(&am, t.q, s.tol2, &mut hkl, &mut inlier);
    let (mut sq, mut score) = (0.0f64, 0.0f64);
    for i in 0..n {
        let (h, k, l) = (hkl[3 * i], hkl[3 * i + 1], hkl[3 * i + 2]);
        if inlier[i] {
            let (qx, qy, qz) = (t.q[3 * i], t.q[3 * i + 1], t.q[3 * i + 2]);
            let dx = am[0] * h + am[1] * k + am[2] * l - qx;
            let dy = am[3] * h + am[4] * k + am[5] * l - qy;
            let dz = am[6] * h + am[7] * k + am[8] * l - qz;
            sq += (dx * dx + dy * dy + dz * dz).f64();
            score += weight(i);
        }
        t.hk[3 * i] = h.f64() as i64;
        t.hk[3 * i + 1] = k.f64() as i64;
        t.hk[3 * i + 2] = l.f64() as i64;
        t.idx[i] = inlier[i];
    }
    t.a_out.copy_from_slice(&am);
    let rmsd = T::of(sq / (count.max(1) as f64)).sqrt();
    (rmsd, count, T::of(score))
}

fn offsets(o: &[i64], total: usize, what: &str) -> PyResult<Vec<usize>> {
    let bad = || PyValueError::new_err(format!("{what} offsets must rise from 0 to {total}"));
    if o.is_empty() || o[0] != 0 || o[o.len() - 1] != total as i64 {
        return Err(bad());
    }
    if o.windows(2).any(|p| p[1] < p[0]) {
        return Err(bad());
    }
    Ok(o.iter().map(|&v| v as usize).collect())
}

type Outputs<T> = (Vec<T>, Vec<T>, Vec<i64>, Vec<T>, Vec<bool>, Vec<i64>, Vec<T>);

#[allow(clippy::too_many_arguments)]
fn refine<T: Real>(
    a: &[T],
    a_off: &[usize],
    q: &[T],
    q_off: &[usize],
    w: Option<&[T]>,
    s: &Settings<T>,
    steps: usize,
    n_threads: usize,
) -> PyResult<Outputs<T>> {
    let (c_total, f_total) = (a.len() / 9, a_off.len() - 1);
    let n_pairs: usize = (0..f_total)
        .map(|f| (a_off[f + 1] - a_off[f]) * (q_off[f + 1] - q_off[f]))
        .sum();
    let mut ao = vec![T::of(0.0); 9 * c_total];
    let mut hist_c = vec![T::of(0.0); steps * c_total];
    let mut hk = vec![0i64; 3 * n_pairs];
    let mut idx = vec![false; n_pairs];
    let mut tasks = Vec::with_capacity(c_total);
    {
        let (mut ao_r, mut hist_r) = (ao.as_mut_slice(), hist_c.as_mut_slice());
        let (mut hk_r, mut idx_r) = (hk.as_mut_slice(), idx.as_mut_slice());
        for f in 0..f_total {
            let (lo, hi) = (q_off[f], q_off[f + 1]);
            let n = hi - lo;
            for c in a_off[f]..a_off[f + 1] {
                let (a_out, rest) = std::mem::take(&mut ao_r).split_at_mut(9);
                ao_r = rest;
                let (hist, rest) = std::mem::take(&mut hist_r).split_at_mut(steps);
                hist_r = rest;
                let (hk_c, rest) = std::mem::take(&mut hk_r).split_at_mut(3 * n);
                hk_r = rest;
                let (idx_c, rest) = std::mem::take(&mut idx_r).split_at_mut(n);
                idx_r = rest;
                let mut b = [T::of(0.0); 9];
                b.copy_from_slice(&a[9 * c..9 * c + 9]);
                tasks.push(Task {
                    b,
                    q: &q[3 * lo..3 * hi],
                    w: w.map(|w| &w[lo..hi]),
                    a_out,
                    hist,
                    hk: hk_c,
                    idx: idx_c,
                });
            }
        }
    }
    let per_cand: Vec<(T, i64, T)> =
        in_pool(n_threads, || tasks.into_par_iter().map(|t| refine_one(t, s)).collect())?;
    // per frame, the candidates' losses summed in order
    let mut hist = vec![T::of(0.0); steps * f_total];
    for f in 0..f_total {
        for c in a_off[f]..a_off[f + 1] {
            for st in 0..steps {
                hist[f * steps + st] = hist[f * steps + st] + hist_c[c * steps + st];
            }
        }
    }
    let rmsd = per_cand.iter().map(|r| r.0).collect();
    let n_indexed = per_cand.iter().map(|r| r.1).collect();
    let score = per_cand.iter().map(|r| r.2).collect();
    Ok((ao, rmsd, n_indexed, score, idx, hk, hist))
}

macro_rules! refine_py {
    ($name:ident, $t:ty) => {
        /// Refine every candidate of every frame (see the module's documentation).
        #[pyfunction]
        #[pyo3(signature = (a, a_offsets, q, q_offsets, weights, q_tolerance, lr, max_iters, reassign_every, min_indexed, n_threads=1))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            a: PyReadonlyArray2<'py, $t>,
            a_offsets: PyReadonlyArray1<'py, i64>,
            q: PyReadonlyArray2<'py, $t>,
            q_offsets: PyReadonlyArray1<'py, i64>,
            weights: Option<PyReadonlyArray1<'py, $t>>,
            q_tolerance: f64,
            lr: f64,
            max_iters: usize,
            reassign_every: i64,
            min_indexed: i64,
            n_threads: usize,
        ) -> PyResult<(
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )> {
            let (c, ac) = (a.as_array().nrows(), a.as_array().ncols());
            let (n, qc) = (q.as_array().nrows(), q.as_array().ncols());
            if ac != 9 || qc != 3 {
                return Err(PyValueError::new_err("a (C, 9), q (N, 3)"));
            }
            let a_off = offsets(a_offsets.as_slice()?, c, "candidate")?;
            let q_off = offsets(q_offsets.as_slice()?, n, "peak")?;
            if a_off.len() != q_off.len() {
                return Err(PyValueError::new_err("one run of candidates and of peaks per frame"));
            }
            let w = match &weights {
                Some(w) => Some(w.as_slice()?),
                None => None,
            };
            if w.is_some_and(|w| w.len() != n) {
                return Err(PyValueError::new_err("weights (N,)"));
            }
            let (av, qv) = (a.as_slice()?, q.as_slice()?);
            let steps = max_iters;
            let settings = Settings::<$t> {
                tol2: (q_tolerance * q_tolerance) as $t,
                bc1: (0..steps).map(|s| (lr / (1.0 - 0.9f64.powf((s + 1) as f64))) as $t).collect(),
                bc2: (0..steps).map(|s| (1.0 - 0.999f64.powf((s + 1) as f64)).sqrt() as $t).collect(),
                reassign: if reassign_every > 0 { reassign_every as usize } else { 0 },
                min_indexed,
            };
            let (ao, rmsd, n_indexed, score, idx, hk, hist) =
                py.detach(|| refine::<$t>(av, &a_off, qv, &q_off, w, &settings, steps, n_threads))?;
            let f = a_off.len() - 1;
            let p = idx.len();
            Ok((
                PyArray1::from_vec(py, ao).reshape([c, 3, 3])?.into_any(),
                PyArray1::from_vec(py, rmsd).into_any(),
                PyArray1::from_vec(py, n_indexed).into_any(),
                PyArray1::from_vec(py, score).into_any(),
                PyArray1::from_vec(py, idx).into_any(),
                PyArray1::from_vec(py, hk).reshape([p, 3])?.into_any(),
                PyArray1::from_vec(py, hist).reshape([f, steps])?.into_any(),
            ))
        }
    };
}

refine_py!(refine_orientations_f32, f32);
refine_py!(refine_orientations_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(refine_orientations_f32, m)?)?;
    m.add_function(wrap_pyfunction!(refine_orientations_f64, m)?)?;
    Ok(())
}
