//! refine_cells: refine orientation and cell of many crystals (probixi/steps/refine_cells).
//!
//! `refine_cells_f32` and `refine_cells_f64` take the peaks `q` in that dtype;
//! everything is computed in float64, like the torch reference:
//! a (C, 3, 3) f64, q (N, 3), offsets (C + 1,) i64 (crystal c's peaks are rows
//! offsets[c] .. offsets[c + 1]), hkl (N, 3) i64, indexed (N,) bool,
//! wavelength (C,) f64 (0 for none), dofs (D, 6) f64 (the template's free cell
//! parameters, columns of T) -> (A (C, 3, 3) f64, hkl (N, 3) i64,
//! indexed (N,) bool, rmsd (C,) f64, improved (C,) bool, dead (C,) bool).
//! One crystal per task; the algorithm is in `kernel`.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::in_pool;

mod kernel;

type Outputs<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<bool>>,
);

macro_rules! refine_cells_impl {
    ($name:ident, $t:ty) => {
        /// Levenberg-Marquardt of each crystal's rotation and free cell
        /// parameters, hkl reassigned between rounds (see the step's docs).
        #[pyfunction]
        #[pyo3(signature = (a, q, offsets, hkl, indexed, wavelength, dofs, q_tolerance, iters, rounds, edge_tolerance, angle_tolerance, n_threads=1))]
        #[allow(clippy::too_many_arguments)]
        fn $name<'py>(
            py: Python<'py>,
            a: PyReadonlyArray3<'py, f64>,
            q: PyReadonlyArray2<'py, $t>,
            offsets: PyReadonlyArray1<'py, i64>,
            hkl: PyReadonlyArray2<'py, i64>,
            indexed: PyReadonlyArray1<'py, bool>,
            wavelength: PyReadonlyArray1<'py, f64>,
            dofs: PyReadonlyArray2<'py, f64>,
            q_tolerance: f64,
            iters: usize,
            rounds: usize,
            edge_tolerance: f64,
            angle_tolerance: f64,
            n_threads: usize,
        ) -> PyResult<Outputs<'py>> {
            let shape = a.as_array().shape().to_vec();
            let (n_c, n) = (shape[0], q.as_array().nrows());
            if shape[1] != 3 || shape[2] != 3 || q.as_array().ncols() != 3 {
                return Err(PyValueError::new_err("a (C, 3, 3), q (N, 3)"));
            }
            if hkl.as_array().nrows() != n || hkl.as_array().ncols() != 3 || indexed.len()? != n {
                return Err(PyValueError::new_err("hkl (N, 3) and indexed (N,) as q (N, 3)"));
            }
            if offsets.len()? != n_c + 1 || wavelength.len()? != n_c {
                return Err(PyValueError::new_err("offsets (C + 1,) and wavelength (C,) for a (C, 3, 3)"));
            }
            if dofs.as_array().nrows() > 0 && dofs.as_array().ncols() != 6 {
                return Err(PyValueError::new_err("dofs (D, 6)"));
            }
            let a = a.as_slice()?;
            let q = q.as_slice()?;
            let off = offsets.as_slice()?;
            let hkl = hkl.as_slice()?;
            let indexed = indexed.as_slice()?;
            let wl = wavelength.as_slice()?;
            let t = dofs.as_slice()?;
            if off[0] != 0 || off[n_c] != n as i64 || off.windows(2).any(|w| w[1] < w[0]) {
                return Err(PyValueError::new_err("offsets must rise from 0 to N"));
            }
            let params = kernel::Params {
                t,
                q_tolerance,
                iters,
                rounds,
                edge_tolerance,
                angle_tolerance,
            };
            let mut a_out = vec![0.0f64; n_c * 9];
            let mut hkl_out = vec![0i64; n * 3];
            let mut indexed_out = vec![false; n];
            let mut rmsd = vec![0.0f64; n_c];
            let mut improved = vec![false; n_c];
            let mut dead = vec![false; n_c];
            py.detach(|| {
                // each crystal owns its rows of the outputs
                let mut work = Vec::with_capacity(n_c);
                let (mut h_rest, mut s_rest) = (&mut hkl_out[..], &mut indexed_out[..]);
                for (c, (((a_c, r), i), d)) in a_out
                    .chunks_mut(9)
                    .zip(rmsd.iter_mut())
                    .zip(improved.iter_mut())
                    .zip(dead.iter_mut())
                    .enumerate()
                {
                    let size = (off[c + 1] - off[c]) as usize;
                    let (h, hr) = std::mem::take(&mut h_rest).split_at_mut(3 * size);
                    let (s, sr) = std::mem::take(&mut s_rest).split_at_mut(size);
                    h_rest = hr;
                    s_rest = sr;
                    work.push((c, a_c, r, i, d, h, s));
                }
                in_pool(n_threads, || {
                    work.into_par_iter().for_each(|(c, a_c, r, i, d, h, s)| {
                        let (lo, hi) = (off[c] as usize, off[c + 1] as usize);
                        let mut a0 = [0.0; 9];
                        a0.copy_from_slice(&a[9 * c..9 * c + 9]);
                        let out = kernel::refine(
                            &a0,
                            &q[3 * lo..3 * hi],
                            &hkl[3 * lo..3 * hi],
                            &indexed[lo..hi],
                            wl[c],
                            &params,
                            h,
                            s,
                        );
                        a_c.copy_from_slice(&out.a);
                        *r = out.rmsd;
                        *i = out.improved;
                        *d = out.dead;
                    })
                })
            })?;
            Ok((
                PyArray1::from_vec(py, a_out).reshape([n_c, 3, 3])?.into_any(),
                PyArray1::from_vec(py, hkl_out).reshape([n, 3])?.into_any(),
                PyArray1::from_vec(py, indexed_out),
                PyArray1::from_vec(py, rmsd),
                PyArray1::from_vec(py, improved),
                PyArray1::from_vec(py, dead),
            ))
        }
    };
}

refine_cells_impl!(refine_cells_f32, f32);
refine_cells_impl!(refine_cells_f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(refine_cells_f32, m)?)?;
    m.add_function(wrap_pyfunction!(refine_cells_f64, m)?)?;
    Ok(())
}
