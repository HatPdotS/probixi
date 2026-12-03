# Inputs and outputs of the pure functions

2026-12-03, branch `pure-steps`, including the candidate stage (not yet
committed). Every pipeline function that is pure today: its arguments, `Params`
and outputs. Where a function reads state from an object today, the signature
given is the one it takes as a step, and the note says where the value comes
from now.

- Shapes: `N` peaks of a frame; `P` panels; `C` crystals or candidates; `K`
  candidates of a frame; `F` frames; `B` frames of a batch; `H, W` detector;
  `Px = H·W` pixels; `n_bins` radial rings; `R` reflections.
- Types: f32 is float32, f64 float64, i64 int64, bool.
- `Ragged` is values `(total, ...)` plus offsets `(n + 1,)` i64 and the run
  sizes on the host.

## 1. Registered steps

### `lift`: detector positions to q

| | name | shape, dtype | meaning |
|---|---|---|---|
| in | `pos` | (N, 2) f32/f64 | (row, col) px |
| in | `bases` | (P, 10) same dtype | per panel `[min_ss, max_ss, min_fs, max_fs, cx, cy, fs_x, fs_y, ss_x, ss_y]`; P = 0: flat beam-centre map |
| in | `consts` | (5,) same dtype | `[bc_row, bc_col, pix_A, clen_A, wavelength_A]` |
| out | `q` | (N, 3) | `(s_hat − s0)/λ` in Å⁻¹, beam along +z |

Items are peaks. Triton takes f32 only.

### `project`: q to detector positions

| | name | shape, dtype | meaning |
|---|---|---|---|
| in | `q` | (N, 3) f32/f64 | Å⁻¹ |
| in | `bases`, `consts` | as for `lift` | |
| out | `xy` | (N, 2) | (row, col) where `λq + s0` meets the plane `z = clen`; NaN off every panel |

Items are reflections. Triton takes f32 only.

### `refine_orientations`: refine candidate orientations with B known

| | name | shape, dtype | meaning |
|---|---|---|---|
| in | `A` | `Ragged` over frames, (K_f, 3, 3) f32/f64 | candidates per frame |
| in | `q` | `Ragged` over frames, (N_f, 3), A's dtype | peaks per frame |
| in | `weights` | `Ragged` over frames, (N_f,), or None | detection posteriors (None: all 1) |
| params | `q_tolerance`, `lr`, `max_iters`, `reassign_every`, `min_indexed` | | Adam steps on the axis-angle; inlier tolerance; `reassign_every` ≤ 0 never reassigns |
| out | `A` | `Ragged` over frames, (K_f, 3, 3) | refined candidates |
| out | `rmsd`, `soft_score` | `Ragged` over frames, (K_f,) A's dtype | inlier rms residual; weighted inlier count |
| out | `n_indexed` | `Ragged` over frames, (K_f,) i64 | inliers |
| out | `indexed` | `Ragged` over frames, (K_f N_f,) bool | candidate-major: each candidate's run of the frame's peaks |
| out | `hkl` | `Ragged` over frames, (K_f N_f, 3) i64 | same layout |
| out | `history` | (F, max_iters), A's dtype, on the device | per frame, the loss summed over its candidates per step |

Items are frames. Every backend takes every size: the Triton kernel (f32)
loops over chunks of peaks, the Rust kernel (f32, f64) runs a task per
candidate. No host sync, given the host sizes of `A` and `q`.
Backends are compared on the eligible candidates only (`n_indexed ≥
min_indexed` in either output; step-backends.md §9) and on `history`.
`indexer.refine.refine_multiframe_known_B` keeps the list form (one
`RefineResult` per frame, views of the runs).

### `pair_cc`: correlation of crystals with their partners

| | name | shape, dtype | meaning |
|---|---|---|---|
| in | `offsets` | (n + 1,) i32/i64 | crystal i's reflections are rows `offsets[i]:offsets[i+1]` of both sides |
| in | `keys_a`, `vals_a`, `groups_a` | (Ta,) i32/i64, f32/f64, i32/i64 | ASU slot or packed hkl (sorted within a crystal), intensities, resolution group (outside `0..n_groups-1`: masked) |
| in | `keys_b`, `vals_b` | (Tb,) i32/i64, dtype of `vals_a` | the partners' reflections (same layout) |
| in | `partners` | (n, C) i32/i64 | C partner crystals per crystal |
| params | `n_groups` | int | |
| out | `cc` | (n, C) dtype of `vals_a` | mean over the groups of the Pearson CC on shared reflections (a key matches the partner's first equal key); a group with under two shared or no spread adds 0 |
| out | `novl` | (n, C) i32 | shared reflections |

Items are crystals. Sums are float64 on every backend (the reference on MPS:
float32). No host sync: the reference walks the (reflection, partner) grid in
chunks sized by shapes, the kernels find each run's search depth themselves.
Triton and Rust take f32 or f64 values.

### `refine_cells`: refine orientation and cell of many crystals

| | name | shape, dtype | meaning |
|---|---|---|---|
| in | `A` | (C, 3, 3) f32/f64 | starting orientations |
| in | `q` | `Ragged` over crystals, (N_c, 3) f32 | the crystal's peaks (a frame's candidates each carry a copy) |
| in | `hkl` | `Ragged`, (N_c, 3) i64 | starting assignment |
| in | `indexed` | `Ragged`, (N_c,) bool | starting inliers |
| in | `wavelength` | (C,) f64 | Å; 0 for none (every residual then counts as across the beam) |
| params | `dofs` | tuple of 6-tuples | the template's free cell parameters, columns of T (`dofs_of(cell)`) |
| params | `q_tolerance` | float | inlier tolerance, Å⁻¹ |
| params | `iters`, `rounds` | int, int (8, 2) | LM steps per round; rounds, with hkl reassigned between them |
| params | `edge_tolerance`, `angle_tolerance` | float (0.05, 3° in rad) | the cell prior is a third of each |
| out | `A` | (C, 3, 3) f64 | |
| out | `hkl`, `indexed` | `Ragged` i64, bool | new |
| out | `rmsd` | (C,) f64 | over the final inliers |
| out | `improved` | (C,) bool | the whitened mean square did not grow |
| out | `dead` | (C,) bool | too few peaks for the parameters, singular, or non-finite |

Items are crystals. Float64 on every backend; the reference runs on the
device (MPS has no float64).

### `cell_check`: cell, B, U and the cell match

| | name | shape, dtype | meaning |
|---|---|---|---|
| in | `A` | (C, 3, 3) | |
| params | `target` | 6-tuple | a, b, c (Å), α, β, γ (rad) |
| params | `edge_tolerance`, `angle_tolerance` | float | relative; rad |
| out | `cell` | (C, 6) f64 | a, b, c, α, β, γ |
| out | `B`, `U` | (C, 3, 3) dtype of A | `B = M⁻ᵀ` (a along x, b in xy), `U = A B⁻¹` |
| out | `valid` | (C,) bool | false where `B_to_cell` / `cell_to_B` raise |
| out | `match` | (C,) bool | valid, sorted edges within tolerance, sorted angles within tolerance |

Items are crystals. Backends: reference, Triton (CUDA), Rust (CPU), each in
float32 and float64. The kernels invert by adjugate over determinant (the
reference by LU), so `valid` may differ only at a determinant of zero to
rounding; where the cell is invalid `B` is the identity and `U = A`, and the
`cell` of a singular `A` is unspecified (nan or inf).

## 2. Pure tensor functions of the candidate stage

All in `indexer/candidates.py`, on padded (F, K) tensors, with no sync.

| function | inputs | outputs |
|---|---|---|
| `rank(soft, rmsd, n_indexed, valid, min_indexed)` | (F, K) f32, f32, i64, bool; int | `order` (F, K) i64 (eligible first, each group in score order), `n_eligible` (F,) i64 |
| `take(ranked, start, count)` | `Ranked`; ints | `index` (F, count) i64, `real` (F, count) bool |
| `first_pass(passed)` | (F, R) bool | `col` (F,) i64, `hit` (F,) bool |
| `pad_frames(values, fill)` | list of (K_f, ...) | (F, K_max, ...), `valid` (F, K_max) bool. Driver packing: a loop over frames, no sync |

## 3. Pure, not yet registered

### Peak finding (`peakfinding/peaks`)

| function (today) | inputs | outputs | note |
|---|---|---|---|
| `annulus_count(mask, inner, outer, dtype)` | mask (H, W) bool; radii 4, 9 | (H, W): valid pixels in the box annulus, ≥ 1 | setup; the finder caches it by mask version |
| `mask_denominator(mask, kernel)` | mask (H, W); 5×5 smoothing kernel | (H, W) ≥ 1e-12 | setup |
| `matched_filter_denominator(mask, kernel)` | mask (H, W); kernel (k, k) | (H, W): `Σ u² m` | setup, one per kernel (σ 1, 1.6, 2.4; 7, 11, 15 px) |
| `local_mean_var(residual, mask, inner, outer, count, clip_hi)` | residual (B?, H, W); mask; radii; count (H, W); clip (H, W) | mean, var (B?, H, W) | part of the effective background |
| `smooth_logits(logits, kernel, mask, den)` | logits (H, W); 5×5 kernel; mask; denominator | (H, W) masked local average | `smooth_logits_batch` for (B, H, W) |
| `matched_filter_z(z, kernel, mask, den, zm)` | z (H, W) or (B, H, W); kernel (k, k); mask; denominator | T_s, same shape as z | T = max over the three kernels. On `batch-pipeline` it is divided by the per-kernel scale |
| threshold (inline in `PeakFinder._extract`) | T (or posterior), mask (H, W) bool; `mf_threshold` (or posterior threshold) | binary (H, W) bool | |
| `filter_blobs(stats, size_min, size_max, eccentricity_max, peakedness_min, footprint_scale, threshold, footprint_tolerance)` | `BlobStats`: size, eccentricity, peakedness, response_max (n,); 2, 30, 5, 1.2, max(σ), T, 4 | keep (n,) bool | with `footprint_cap(response_max, scale, threshold, tolerance)` → cap (n,). Registered: step `filter_blobs(size, eccentricity, peakedness, response_max, Params) → (keep, cap)`, items blobs, reference, Triton and Rust in f32/f64; the old functions are facades |

### Indexing (`indexer/indexer.py`)

| function (today) | inputs | outputs | note |
|---|---|---|---|
| `_cap_peak_data` | positions (N, 2), intensities, sigmas, weights, bg sum, n_pixels, n_masked (N,), each optional; `max_index_peaks` (None by default) | the same seven, the brightest `cap` | registered: `cap_peaks(positions, intensities, sigmas, weights, peak_bg, peak_npix, peak_nmask, Params(cap))`, each a `Ragged` over frames (or None), items frames, output sizes `min(N_f, cap)` from the host sizes; ties in peak order, NaN brightest. Reference, Triton (CUDA) and Rust (CPU), bit for bit; `Indexer._cap_peak_data` and `_cap_frames` are its facades |
| `_seed_keep_indices` | q (N, 3), intensities (N,) or None; `max_seed_peaks` 80 | index (≤ 80,) i64 or None | brightest, else the lowest \|q\|. Registered: step `select_seed_peaks(q, intensities, Params(cap)) → (index, capped)`, items frames: `index` is `arange(N)` where nothing is dropped (the facade's None), else the cap best, equal keys in index order; reference, Triton and Rust in f32/f64 |

### `batch-pipeline` only

| function (today) | inputs | outputs | note |
|---|---|---|---|
| `FrameRadialNoise._frame_models` → `frame_background` | frames (B, Px) f32. From the `FileModel`: s, read, weight, cap (Px,); gain; ring index (Px,) i64; good (n_bins,) bool, ring_info, reference profile (n_bins,). valid (H, W) bool. Constants: 1 Fisher step, Huber 4, clip 5σ, local annulus 4–9 px | mean, var (B, Px); profile (B, n_bins); level, sigma (B,) | reads `_radial`, `valid_mask`, `_reference_profile` off the model today. The 10 ms/frame hot path |
| `errmodel._fit` | per reference reflection: y, v0 (R,) f64; n_pixels (R,) i64; edge kind (R,) str; band (R,) i64 | pooled factor; per-disk-size and per-(kind, band) factors with counts | NumPy, once per run; needs ≥ 1000 per cell |
| `errmodel._factors` | the fit; n_pixels, kind, band (R,) | factor (R,) | |
| apply (SQL `UPDATE` today) | v0 = background_model_var · n_bg / n_pixels (R,); factor (R,); gain | err_a = v0 · factor, err_b = gain (R,) | elementwise |
| `errmodel._score` | y, background, var (R,); gain | robust variance, tail ratios | held-out check |
