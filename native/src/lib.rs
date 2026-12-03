//! probixi_native: the CPU (Rust) kernels of probixi's pipeline steps
//! (docs/design/step-backends.md §10).
//!
//! numpy arrays in and out, C-contiguous; nothing here links torch. Every call
//! releases the GIL and runs on a pool of `n_threads` (1 = the calling thread).
//! One module per step in `steps/`, registered there with one line each. Bump
//! [`PROTOCOL`] whenever a signature or a returned layout changes;
//! probixi/steps/_native.py refuses a build of another protocol.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

mod steps;

const PROTOCOL: u32 = 1;

/// Run `f` on a rayon pool of `n_threads`, or on the calling thread for 1.
pub(crate) fn in_pool<R: Send>(n_threads: usize, f: impl FnOnce() -> R + Send) -> PyResult<R> {
    if n_threads <= 1 {
        return Ok(f());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(pool.install(f))
}

#[pymodule]
fn probixi_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PROTOCOL", PROTOCOL)?;
    steps::register(m)
}
