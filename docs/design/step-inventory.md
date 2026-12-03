# Step inventory

2026-12-03. Every computation in the per-frame pipeline, read as a candidate
pure step: what exists, what it needs, and its inputs and outputs. The rules
are in `step-backends.md`:
- pure functions over tensors;
- one frozen `Params`;
- no host syncs inside a step;
- no selection by size.

- **M** = `main` (branch `pure-steps`); **B** = `batch-pipeline` (89c5c4f,
  the prototype the batched branch ports).
- Shapes: `H, W` detector; `B` frames in a batch; `N` peaks of a frame; `K`
  orientation candidates; `M` predicted reflections of a crystal; `P` pixels
  (`H·W`); `n_bins` radial rings. Images are float32 unless noted.
- **Have**:
  - **step**: registered in `probixi/steps`;
  - **pure**: pure math, not yet a step;
  - **nearly**: pure math, but reads object state or syncs with the host;
  - **impure**: mutates state, uses identity caches, or loops over items on
    the host.
- Costs are ms per PAL frame on an A100, measured on B.

How each impure function splits into a fast pure core and the driver's
control flow is in `pure-cores.md`.

## A. Decode

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `plan_chunks` | M `io/_compressed.py` `Layout`, `pack`; B `io/device_file.py` `_prepare` | chunk bytes, HDF5 filter settings | block table (K, 4) int64, verbatim copies, per-frame shuffle flags, adler32 | host Python on bytes, between I/O calls | stays host-side driver code; not a step |
| `decode` | M `kernels/decode.py` `Decoder.decode`; B `DeviceFile._decode_device` | packed bytes (uint8, device), block table, shuffle (B, 2), checksums, dtype, (H, W) | frames (B, H, W) in the stored dtype | impure: scratch buffers grow and are reused; decoder cache keyed by codec; syncs `bool(status.all())` and the Adler `.tolist()`; a host loop of copies. Kernels: nvCOMP + Triton `unshuffle`, `adler_partials`. No torch reference; the fallback is h5py on the CPU | status and checksum as output flags, so the driver raises; torch references for unshuffle and Adler; the codecs keep a CPU-library reference (h5py, hdf5plugin), which can only run on the CPU. 0.4 ms |
| `cbf_decode` | `kernels/cbf.py` `decode` (M = B) | stage (F, stride) uint8 on the device, lens (F,) int32, count = H·W | (F, H·W) int32, then the pixel dtype | syncs: `nonzero` of the 0x80 markers, `.tolist()` of counts and errors, raises inside. Triton kernels; reference numpy `io/cbf.py` `decode_byte_offset` | error and count outputs; the reference ported to torch; an unchecked limit of 2³¹ bytes per batch made explicit |
| I/O | M `iter_frames`, `iter_gpu_frames`; B `FilePool`, `DeviceFile` staging, `_decode_inflate` | files | bytes in pinned RAM, on the device | I/O | driver. B's `DeviceFile` has no reference path, and an unsupported layout silently becomes h5py under `strict`: fix when touched |

## B. Background: `main`'s running noise model

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `clean_frame` | M `noise/model.py` `clean`, `value_ok` | frame (H, W), value flags, mean (H, W) | frame', ok (H, W) bool | nearly: reads `pixel.mean_`; returns the input itself when there are no flags. In B, `clean` also calls `observe` | mean as an argument |
| `frame_level` | M `Probixi` blank screen; B `batch._levels` | frames (B, H, W), valid (H, W) bool, stride | level (B,) | nearly: `float(mean)` sync and the screen decision inline | levels out; the driver decides (one sync per batch) |
| `noise_update` (fold) | M `noise/model.py` `update`; `_radial.py`, `_panel.py`; `Probixi._update_noise` | `NoiseState`: pixel mean, M2 (H, W), n (); radial mean, M2 (n_bins,); panel stats; masks. frame (H, W). Params: mode, decay, robust k 5 / min 4, warmup 16, sources | new `NoiseState` | impure: in-place `add_`, `n += 1`, host counter `_n_host`; warmup commits the mask and bumps `_mask_version`; the drift log copies to the host per frame unless switched off; `tensor_key` caches. Kernels `noise.update_pixel`, `update_stat`, `panel` (take the model) | state in, state out. Fix which state scores frame k: today a (B, H, W) item is folded whole and then scored once, so the batch size changes the results |
| `noise_predict` | M `model.py` `predict`; views `predict` | `NoiseState`, combination weights, `var_scale` | mean, var (H, W); mask | nearly: shrinkage from the host counter; the mask returned is the live buffer. Kernel `predict_maps` (takes the model; `_i32_cache`) | tensors in; the mask copied or passed explicitly |
| `frame_scale` | M `noise/scale.py` `ScaleReference.estimate` | frame (H, W), predicted mean, sample index (S ≤ 40000) | scale, sigma, offset | impure: the sample index is cached from the first mask; weakref deque of pending scales; `nonzero`, `.tolist()` | sample index as a setup output; scalars returned as tensors |

## C. Background: the batched per-file model (B only)

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `reference_stats` | B `batch.fit_batch` (first part) | ≤ 64 frames spread over the file, valid mask | centre, spread, ceiling (H, W); level_ref | pure core (top-k trimming), but decodes inside and syncs `float(median)` | frames as an argument; the driver decodes |
| `fit_file` (fold) | B `FrameRadialNoise.fit_radial` | ≤ 400 frames × 2 passes, centre/spread/ceiling, blank frames, gain (optional); ring index (P,), panel map | `FileModel`: s, read, weight (P,); gain; cap; hot (H, W); rho (4 offsets); good, ring_info (n_bins,); reference profile | impure: mutates `valid_mask`, `_mask_version`, `_radial`, `pixel.n_`, gain, read_var; the reference profile is kept across files; syncs in the photon-transfer fit. 13 s per PAL file | a fold: `radial_seed` → per batch `radial_sums` (additive) → `radial_update` → frozen `FileModel`. Reference only (once per file) |
| `frame_background` | B `FrameRadialNoise._frame_models` (+ `_ring_fit`, `_local`, `deviance_z`) | frames (B, P), `FileModel`, valid (P,) | mean, var (B, P); profile (B, n_bins); level, sigma (B,) | pure given its model (reads `_radial`, `valid_mask`, `_reference_profile`) | arguments explicit; a step; Triton kernel (hot path). 10.3 ms |
| `prepare` / `observe` | B `radial_frame.py`, `batch._prepared` | the stack and its views | writes `pixel.mean_`, `M2_`, frame scale | impure: weakref identity cache, `.tolist()`, invalidates the finder | delete: the driver passes mean and var to the score steps |
| `mf_scales` | B `FrameRadialNoise.mf_scale` | matched-filter kernels, rho | (3,) scales | pure content; host float64; cached by `data_ptr` | setup step per `FileModel`; `matched_filter` takes it |
| `calibrated_z` | B `radial_frame.py` | — | — | dead (the table is always None; `_rng` never set) | drop |
| `frame_scale` (batched) | B `RadialScale` | none: reads the model's last frame | scale, sigma | impure; would be stale for a 3-D item (`observe` skips those; batch mode passes 2-D views) | level and sigma from `frame_background` |

## D. Peak finding (shared)

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `mask_constants` | `peaks/neighborhood.py` (denominators, annulus count) | mask (H, W) bool, kernels | smoothing and matched-filter denominators (H, W), annulus count | pure; cached on the finder by mask version; global `_BOX_KERNEL_CACHE` | setup step per mask |
| `effective_background` | `PeakFinder` `_effective`; `local_mean_var` | frame(s), mean, var, mask, annulus count, gain, read_var; inner 4, outer 9, clip 5σ, flux-variance floor; eigen modes (optional) | mean_eff, var_eff (H, W) | pure given its arguments; gain, read_var and modes come from noise attributes | arguments explicit; fused into the score kernel |
| `pixel_score` | `PeakFinder.score`; `smooth_logits` | frame, mean_eff, var_eff, mask, 5×5 kernel, smoothing denominator, kappa, log prior | excess, z, log_bf, posterior (H, W) | nearly: `FusedScorer` is cached on the finder and calls back into it; the 3-D path is torch only. Kernel `score` (5 launches; needs 3 MF kernels, CUDA f32, no eigen modes; B adds `not per_frame`) | tensors in; (B, H, W) stacks native. 4.7 ms |
| `matched_filter` | `neighborhood.matched_filter_z`; B `matched_filter_z_stack` | z (B, H, W), mask, 3 kernels (σ 1, 1.6, 2.4), denominators, per-kernel scale (B) | T = max_s T_s (B, H, W) | pure in M; in B, divides by `mf_scale` and caches T by weakref identity (a cleaned frame misses silently) | stack form, optional per-kernel scale (for B). 3.0 ms |
| `threshold` | `PeakFinder._extract` | T or posterior, mask, threshold | binary (B, H, W) bool | pure | step (or fused) |
| `label_components` | `peaks/blobs.py`; kernel `blobs.label_nodes` | binary, connectivity, ≤ 64 iterations | labels (H, W) long, n_blobs | syncs (`nonzero`, `torch.equal` every 4th iteration, `unique`). The 64-iteration cap can split a blob without a flag. **Kernel: over 4096 foreground pixels, the frame silently goes to torch** | capacity, count and overflow; a convergence flag; no size fallback (A′2) |
| `blob_stats` | `blobs.py`; kernel `blobs.blob_stats` | labels, n_blobs, excess, z, log_bf, posterior, var_eff, mean_eff, T, mask | `BlobStats`: 17 arrays (n,), n_masked | syncs (`nonzero`, `meta.tolist()`); global `_COORD_CACHE`; mutates `n_masked`. **Kernel: over 1024 blobs, or a blob over 2048 px, the frame silently goes to torch** | as `label_components`; the kernel already writes [n_blobs, n_keep, oversize] (A′2) |
| `filter_blobs` | `blobs.select_blobs`; fused in the kernel | size, eccentricity, peakedness, response; Params: size 2..30, eccentricity ≤ 5, peakedness ≥ 1.2, footprint scale; `max_peaks` | keep (n,) bool | pure; over `max_peaks`, an empty frame | step (fused with `blob_stats`) |
| `to_peaks` | `blobs.compact`; `PeakFinder` → `list[Peak]` | stats, keep | peaks as `Ragged` over frames: pos (N, 2), I, σ, w, bg, n_pix, n_masked (N,) | syncs (`nonzero`, 16 `.tolist()`); host `Peak` objects | `Ragged` output (B3) |

## E. Indexing (shared)

One lattice round, M `Indexer.index_lattices`:
1. per frame: seed;
2. one `refine_orientations` call for all frames;
3. per frame, candidates in rank order: `refine_cell`, accept, `match_cell`, stopping at the first match. B goes rank by rank over all unresolved frames, with one batched `refine_cells` per rank;
4. per frame: `same_lattice`, the optional enrichment gate (integrates), then `peel`.

The host decides at every gate.

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `cap_peaks` | `Indexer._cap_peak_data` | the 7 peak arrays (N,); `max_index_peaks` | the same, top N' | pure | step on `Ragged` |
| `lift` | step | pos (N, 2), bases (P, 10), consts (5,) | q (N, 3) | **step**, Triton | called again in `peel` instead of reusing q |
| `select_seed_peaks` | `_seed_keep_indices` | q (N, 3), I (N,); `max_seed_peaks` 80 | index (≤ 80,) | pure | step |
| `seed_orientations` | `_seed_orientations`, `seed.sphere_seed_candidates` | q (Ns, 3) f32, w (Ns,); B_target (3, 3), q_tolerance, n_directions; Params: n_spin, top_directions, max_candidates, adaptive_sparse, sparse threshold and scale | A (K, 3, 3), K = 64 (128 sparse) | nearly: global `_target_axes` cache keyed by `tensor_key`; syncs (`any`, `sum`; `linalg.inv` on CUDA, B uses `inv_ex`); one frame per call in a host loop | step over frames (`Ragged`); `inv_ex`; kernel later. 3.6 ms |
| `refine_orientations` | step | A per frame (K, 3, 3), q (N, 3), w (N,); Params: q_tolerance, lr, max_iters, reassign_every (+ min_indexed in M) | per frame: A (K, 3, 3), rmsd, soft_score, n_indexed (K,), indexed (K, N), hkl (K, N, 3); history (M) | **step**, Triton. Kernel caps: M 128 peaks and candidates, B 8192 peaks. The reference syncs on every Adam step (`float(loss.item())`) | kernel over peak chunks, no cap (A′1); the reference without per-step syncs. 1.3 ms |
| `rank_candidates` | `_build_indexing_result` | soft_score, rmsd, n_indexed (K,); optional `rank_sigma` re-scoring (A, hkl, q); min_indexed | order (K,), eligible (K,) bool | pure math, but `argsort().tolist()` and `n_indexed.tolist()` (B also `rmsd`) on the host | step returning order and eligibility on the device |
| `refine_cell` | M `indexer/refine.py` `refine_cell` → `kernels/refine_cell.py` (NumPy); B `refine_cells` → Triton `refine_batch` | per crystal A (3, 3), q (N, 3), hkl (N, 3), indexed (N,); template (lattice type, unique axis), wavelength; Params: q_tolerance, iters, rounds 2, edge and angle tolerance | A, hkl, indexed, rmsd, improved, dead | impure in M: host NumPy on every device, one crystal per call. B: float64 Triton, one program per crystal, peaks in chunks of 16 (no cap), one sync | B's kernel as the backend; a float64 torch reference on the device (A′3). 3.4 ms (B) |
| `split_A` | `lattice.B_to_cell`, `cell_to_B`; U = A B⁻¹ | A (3, 3) | cell (6,), B, U (3, 3) | syncs (`inv`, `.tolist()`); Python math; `acos` can raise. B inverts on the host | batched over crystals, `inv_ex` on the device, cell as a tensor |
| `match_cell` | `_cell_matches_target` | cells (C, 6), target; edge and angle tolerance | match (C,) bool | pure, but on host floats one crystal at a time | vectorised step |
| `accept` / build result | `_build_indexing_result`, B `_accept_candidate` | rows above, frame arrays | `IndexResult` | impure: first-match loop with early exit; `float(rmsd)`; reads `_adu_per_photon`; `IndexResult` mutated later | driver code over the steps' outputs; results built once at the end |
| `same_lattice` | `_same_lattice` | A_new, A_prev (3, 3) f64; tolerance 0.02 | bool | syncs (`solve`, `float(det)`, `float(norm)`); a Python loop over pairs | step over (C, C') pairs |
| `peel` | inline in `index_lattices` | positions (N, 2), A (3, 3), radius, 6 peaks minimum; the 7 peak arrays | live (N,) bool, continue (F,) bool | syncs (`inv`, `int(sum)` ×2); boolean compaction | step returning masks; no compaction inside |
| `indexing_params` | `Indexer.set_target_cell` | cell, q_tolerance (fraction), n_directions | B_target, q_tolerance, n_directions | impure (mutates the indexer); `float(min norm)` | built once into `Params` / `RunModel` |

## F. Prediction and integration (shared; once per crystal today)

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `estimate_mosaicity` | `indexer/rocking.py` | q of indexed peaks (n, 3), wavelength; Params: bandwidth, mosaicity bounds, domain size | eta, r_size | nearly: two `float()`; a size gate on n | per-crystal tensors out |
| `predict_reflections` | `indexer/predict.py` | A (3, 3), q_max, eta, r_size, wavelength, bandwidth, sigma, partiality threshold, centring, frame shape; geometry | hkl (M, 3) long, positions (M, 2), q (M, 3), excitation error (M; M only), resolution (M,) | nearly: data-dependent M; syncs (`.tolist()` of the hkl box, `nonzero` ×2); the hkl box is rebuilt per crystal; positions via the `project` step | capacity, count and overflow over crystals (`Ragged`). 3.2 ms |
| `spot_enrichment` | `integrate.spot_enrichment` | positions (M, 2), excess, var (H, W), valid; threshold 5, radius 2 | n_bright, enrichment, p | syncs (stacked `.tolist()`; `gammainc` on the CPU); the frame's bright map recomputed per crystal | frame part as its own step, once per frame; p on the device |
| `integrate_disks` | `integrate.integrate_rings` | positions (M, 2), excess, var, mean (H, W), valid; adu_per_photon, n_bg, radii (disk, inner, outer; scalar or per reflection) | per reflection: intensity, sigma, peak, background, n_pixels, background_model, background_model_var, n_total, n_masked | nearly: `float(r_out.max())`, `torch.unique`; pixel ownership within one crystal only; no kernel | step over all crystals of a batch (decision 4: ownership across crystals); Triton kernel. 9.9 ms with enrichment and summaries |
| `crystal_summaries` | `Indexer._integrate_result` | resolution, I, σ, peaks, indexed; Params: I/σ cut, bins, min reflections | falloff limit, diffraction limit, enrich_p, profile radius, keep | impure: writes about 17 fields of `IndexResult`; early returns; many syncs | step returning a per-crystal table |
| `disk_overlaps` | `integrate.disk_overlaps` via `_flag_overlaps` | positions (ΣM, 2), radius (ΣM,), panel ids | n_overlap (ΣM,) | impure: reads and clears private fields; a Python loop in blocks of 512 with `nonzero` | step per frame. 3.0 ms |

About 16 host syncs per crystal across `_integrate_result`.

## G. Output

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `to_rows` | `io/db.py` `DuckDBOffloader.write`; `writer._format_crystal` | per frame and crystal results | DuckDB rows (frames, crystals, reflections: h, k, l, intensity, sigma, peak, background, fs, ss, panel, resolution, n_pixels, background_model, background_model_var, n_total, n_masked, n_overlap; B adds err_a, err_b) | 11 device-to-host copies per crystal and 5 per frame; resolution and panel recomputed on the host | one copy per batch from batch tables (B4). 1.9 ms |

## H. Error model (B, A + B·S)

| step | where | inputs | outputs | have | need |
|---|---|---|---|---|---|
| `error_model_features` | `io/errmodel.py` (SQL) | per reflection: intensity, n_pixels, background, background_model, background_model_var, n_bg; panel geometry | y, v0 = background_model_var · n_bg / n_pixels, edge kind and band | SQL over the database after the run | a pure device step at integration |
| `fit_error_model` | `errmodel._fit`, `_factors`, `_score`; `db.fit_model_var_scale` | a 2M-row sample of (y, v0, n_pix, kind, band), frame halves | pooled, per-disk and per-edge factors; held-out check | pure NumPy, run-level | reference only (once per run) |
| `apply_error_model` | `errmodel` (SQL UPDATE) | v0 (R,), factors, gain | err_a (R,), err_b (R,) | SQL in place | elementwise step |

## I. After the run

| step | where | have |
|---|---|---|
| `pair_cc` | ambiguity resolution (`ambigator`) | **step**, Triton; both sides read the longest run on the host |

## Calibration (reference only, once per run)

- M:
  - `calibrate_noise` (blend search, `var_scale`, EM);
  - `fit_photon_transfer`, `background_fluctuation_ratio`, `flux_variance_floor`;
  - `calibrate_threshold`;
  - `fit_eigen_background`;
  - the shadow, static and beamstop exclusions, which edit the masks in place;
  - profile stacking, `choose_aperture`;
  - camera length.
- B: `_calibrate_per_frame`, which calls `observe` per seed frame.

These stay reference only. They call the production steps for everything
else.

## Defects found on the way

- **Stale denominators after threshold calibration.**
  `ThresholdCalibration.apply` clears `_pred_key` to force the matched-filter
  denominators to be recomputed, but they are keyed by `_den_key`.
- **`tensor_key` under `inference_mode`.** It never matches an inference
  tensor, so the panel projector would rebuild with a host sync every frame.
- **`blobs` and `label_components`.** Their 64-iteration labelling cap has no
  convergence flag.
- **CBF decode.** The int32 byte prefix sum caps a batch at 2³¹ bytes, and
  nothing checks it.
