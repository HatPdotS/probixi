//! One module per step; each adds its functions in `register`. One line per step
//! in each list below.

use pyo3::prelude::*;

pub mod lift;
pub mod local_mean_var;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    lift::register(m)?;
    local_mean_var::register(m)?;
    Ok(())
}
