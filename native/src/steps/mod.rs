//! One module per step; each adds its functions in `register`. One line per step
//! in each list below.

use pyo3::prelude::*;

pub mod lift;
pub mod smooth_logits;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    lift::register(m)?;
    smooth_logits::register(m)?;
    Ok(())
}
