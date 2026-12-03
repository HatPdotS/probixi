//! One module per step; each adds its functions in `register`. One line per step
//! in each list below.

use pyo3::prelude::*;

pub mod filter_blobs;
pub mod lift;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    filter_blobs::register(m)?;
    lift::register(m)?;
    Ok(())
}
