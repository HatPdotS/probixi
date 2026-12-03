//! One module per step; each adds its functions in `register`. One line per step
//! in each list below.

use pyo3::prelude::*;

pub mod lift;
pub mod frame_background;
pub mod refine_orientations;
pub mod project;
pub mod pair_cc;
pub mod cell_check;
pub mod refine_cells;
pub mod cap_peaks;
pub mod select_seed_peaks;
pub mod filter_blobs;
pub mod smooth_logits;
pub mod mask_constants;
pub mod local_mean_var;
pub mod matched_filter;
pub mod candidates;
pub mod clean_frames;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    lift::register(m)?;
    frame_background::register(m)?;
    refine_orientations::register(m)?;
    project::register(m)?;
    pair_cc::register(m)?;
    cell_check::register(m)?;
    refine_cells::register(m)?;
    cap_peaks::register(m)?;
    select_seed_peaks::register(m)?;
    filter_blobs::register(m)?;
    smooth_logits::register(m)?;
    mask_constants::register(m)?;
    local_mean_var::register(m)?;
    matched_filter::register(m)?;
    candidates::register(m)?;
    clean_frames::register(m)?;
    Ok(())
}
