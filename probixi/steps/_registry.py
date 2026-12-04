"""Every step: its name and the module that defines it (as ``STEP``).

One line per step. A function joins this list only once it is pure; impure
code keeps calling its kernel through ``probixi.kernels.select``.
"""

STEPS = {
    "lift": "probixi.steps.lift",
    "project": "probixi.steps.project",
    "refine_orientations": "probixi.steps.refine_orientations",
    "pair_cc": "probixi.steps.pair_cc",
    "frame_background": "probixi.steps.frame_background",
    "fit_pass": "probixi.steps.fit_pass",
    "refine_cells": "probixi.steps.refine_cells",
    "cell_check": "probixi.steps.cell_check",
    "cap_peaks": "probixi.steps.cap_peaks",
    "select_seed_peaks": "probixi.steps.select_seed_peaks",
    "rank": "probixi.steps.rank",
    "take": "probixi.steps.take",
    "first_pass": "probixi.steps.first_pass",
    "label_components": "probixi.steps.label_components",
    "filter_blobs": "probixi.steps.filter_blobs",
    "smooth_logits": "probixi.steps.smooth_logits",
    "mask_constants": "probixi.steps.mask_constants",
    "local_mean_var": "probixi.steps.local_mean_var",
    "matched_filter": "probixi.steps.matched_filter",
    "score_frames": "probixi.steps.score_frames",
    "clean_frames": "probixi.steps.clean_frames",
    "predict": "probixi.steps.predict",
    "integrate": "probixi.steps.integrate",
    "seed": "probixi.steps.seed",
}
