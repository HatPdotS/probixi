# Pure cores and the driver

2026-12-03. How each impure function of the pipeline (`step-inventory.md`)
splits into:

- a **pure core**: tensors in, tensors out, vectorised over every item of a
  batch (frames, candidates, crystals, reflections), no host syncs, fixed
  shapes or `capacity` / `count` / `overflow`; it becomes a step and can take
  a kernel;
- the **driver part**: object state, decisions, I/O. It runs between the cores
  and syncs only where it makes a decision, once per batch.

The cores have to be fast, so none of them loops over items on the host, and
none decides anything on the host.

## Patterns

1. **State as values (fold or scan).** A core takes the state and the batch and
   returns the new state. Where the items depend on each other in order (the
   running noise model clips each frame against the statistics before it),
   the core scans inside: one program per independent unit (a pixel) loops
   over the frames. It returns what every frame needs, not only the final
   state, so the result does not depend on the batch size.
2. **Speculate, then select.** "Try candidates in order until one passes" is
   replaced by evaluating the first R candidates of every frame in one batched
   call and taking, per frame, the first that passes, on the device
   (`argmax` over a pass mask in rank order). The driver goes on to the next R
   only while some frame is unresolved, with one sync per chunk.
3. **Masks, not compaction.** Cores return `keep`, `live` or `valid` masks and
   counts. Nothing is compacted inside a core; data is compacted once, when
   it is copied out.
4. **Capacity, count, overflow** for outputs whose size depends on the data
   (peaks, predicted reflections). The driver retries only the overflowing
   items, on the same backend, with more capacity. No fallback to another
   backend and no selection by size.
5. **Setup steps** replace identity caches: the target axes for seeding, the
   hkl box, the matched-filter denominators and scales, the pixel sample of
   the frame scale, panel ids. Each is computed once per run or file and
   passed in.
6. **Host-known counters stay on the host.** The driver counts frames itself,
   so decisions such as the warm-up boundary split a batch without a sync.
7. **Exceptions become flags.** A degenerate cell, a singular matrix or a
   decode error is a `valid` or `error` output (`inv_ex`, clamped `acos`).
   The driver acts on the flag.

## The split

Syncs are per batch of frames (B frames, C crystals). "Today" counts
`main`'s per-item syncs.

### Background

| today | pure core(s) | driver keeps | syncs: today → split |
|---|---|---|---|
| `NoiseModel.update` (running model; pixel, radial and panel views, robust clip, warm-up, drift log) | `noise_scan(state, frames (B,H,W), keep (B,), params) → state′, mean_k, var_k (B,H,W)`: per pixel, a loop over the B frames (clip against the state before each frame, then Welford). Then `view_sums(clipped (B,H,W), bins, panel ids) → (B,n_bins), (B,n_panels)` and a scalar fold of the views | warm-up boundary (host count: the batch is split there), mask commit, per-frame mode reset, the optional drift log | ≥ 1 per frame → 0 |
| `NoiseModel.predict` | `noise_predict(state, n, weights, var_scale) → mean, var`, with n passed in (host count) | which combination | 0 |
| blank screen (`frame_level`) | `frame_level(frames, mask, stride) → level (B,)` and `keep = level ≥ floor` on the device; the scan takes `keep` as weights | the list of screened frames, copied with the rows | 1 per frame → 0 |
| `ScaleReference` (pending scales, weakref deque) | `frame_scale(frames, mean, sample) → scale, sigma, offset (B,)`, with the pixel sample from a setup step | nothing: the scales travel with the rows | 1 per frame → 0 |
| B `fit_radial` (pass 1) | `radial_seed(centre, spread, ceiling, rings) → p0`; `radial_sums(frames (B,P), p, fitmask, last) → sums` (additive); `radial_update(p, sums) → p′` | the passes over the file, the blank list, decoding. The photon-transfer fit stays host-side in the update: once per pass | per file, unchanged |
| B `prepare` / `observe` (weakref transport) | none: `frame_background(frames, FileModel) → mean, var, profile, level, sigma` is already the core | deleted; mean and var go straight to the score cores | 1 per batch → 0 |

### Peak finding

| today | pure core(s) | driver keeps | syncs: today → split |
|---|---|---|---|
| `FusedScorer` (cached on the finder, calls back into it) | `score(frames, mean_eff, var_eff, mask, constants, params) → excess, z, log_bf, posterior, T`, with the constants (5×5 kernel, three matched-filter kernels, denominators, per-kernel scales) from a setup step | nothing | 0 |
| `label_components`, `blob_stats`, `filter_blobs`, `compact` (torch path when the kernel's caps are hit) | `find_peaks(T, maps, mask, params, capacity) → peaks Ragged over frames (pos, I, σ, w, bg, n_pix, n_masked), count (B,), overflow (B,), converged (B,)` | retry the overflowing frames with more capacity; the `max_peaks` gate as a flag | 3–4 per frame → 1 (overflow check) |

### Indexing

| today | pure core(s) | driver keeps | syncs: today → split |
|---|---|---|---|
| per-frame seeding loop, global `_target_axes` cache | `target_axes(B_target, n_directions)` (setup, once per run); `seed(q, w Ragged over frames, axes, params) → A (F, 128, 3, 3), count (F,)` (64 or 128 per frame, decided on the device, `inv_ex`) | nothing | ~3 per frame → 0 |
| `refine_orientations` | already a step; the reference without its per-step `float(loss)` | nothing | 0 (the reference: max_iters → 0) |
| `_build_indexing_result` (rank, then for each candidate: `refine_cell`, keep or revert, `B_to_cell` / `cell_to_B` / U, match, until the first match) | `rank(soft, rmsd, n_indexed) → order (F,K), eligible (F,K)`; `take(order, r0, R) → candidates (F·R)`; `refine_cells(A, q, hkl, indexed per candidate) → A′, hkl′, indexed′, rmsd′, improved, dead` (B's float64 kernel); `cell_check(A (C,3,3), target, tolerances) → cell (C,6), B, U (C,3,3), match (C,), valid (C,)`; keep or revert by `torch.where`; `first_pass(match, eligible) → chosen rank (F,), resolved (F,)` | the loop over chunks of R ranks while a frame is unresolved (R = 1: on 1000 frames each of bR and PAL, `main`'s first eligible candidate matched in every frame that had one, 900 of 900 and 2412 of 2412, since seeding builds the candidates from the target cell); building the `IndexResult`s at the end | 4–6 per candidate → 1 per chunk |
| `_same_lattice` (loop over pairs) | `same_lattice(A_new (F,3,3), A_found (F,L,3,3), found (F,L)) → duplicate (F,)` | nothing | 2–3 per pair → 0 |
| peel (`inv`, counts, compaction) | `peel(q Ragged, A (F,3,3), live (ΣN,), params) → live′, enough (F,)` | the lattice-round loop: stop when no frame has enough peaks left | 3 per frame and round → 1 per round |
| `set_target_cell` (mutates the indexer) | — | built once into the run's Params | once |

### Prediction and integration

All of these run over every crystal of the batch at once, not once per crystal.

| today | pure core(s) | driver keeps | syncs: today → split |
|---|---|---|---|
| `estimate_mosaicity` | `mosaicity(q_indexed Ragged over crystals, wavelength, params) → eta, r_size (C,)`, by segmented reductions | nothing | 2 per crystal → 0 |
| `predict_reflections` (hkl box per crystal, `nonzero`) | `hkl_box(q_max, A bounds)` (setup per run: one box large enough for the cell); `predict(A (C,3,3), eta, r_size, wavelength (C,), box, geometry consts, params, capacity) → reflections Ragged over crystals (hkl, xy, q, excitation, resolution), count (C,), overflow (C,)`; positions through `project` | retry overflowing crystals | ~5 per crystal → 1 (overflow check) |
| `spot_enrichment` (the frame's bright map rebuilt per crystal; `gammainc` on the CPU) | `bright_map(excess, var, valid, threshold, radius) → bright (B,H,W)` once per frame; `enrichment(reflections, bright, frame of crystal) → n_bright, enrichment, p (C,)` (`torch.special.gammainc` on the device) | nothing | 1 per crystal → 0 |
| `integrate_rings` (`float(r_out.max())`, `torch.unique` for ownership) | `integrate(excess, var, mean (B,H,W), valid, reflections, radii, frame of reflection, params) → intensity, sigma, peak, background, n_pixels, background_model, background_model_var, n_total, n_masked (R,)`. The stamp size comes from the configured radii (host-known), and ownership is a scatter-min of distance into a per-frame map, not `unique`. Within one crystal or across the frame's crystals: decision 4 | nothing | 2 per crystal → 0 |
| `_integrate_result` summaries (writes about 17 fields of `IndexResult`) | `summaries(reflections, I, σ, peaks, indexed, params) → falloff limit, diffraction limit, enrich_p, profile radius, keep (C,)`, by segmented binning and quantiles | the enrichment gate's decision (keep the lattice, per frame and round), as a mask | ~8 per crystal → 0 (the gate joins the round's sync) |
| `disk_overlaps` (`_flag_overlaps`: private fields, loop in blocks of 512) | `overlaps(xy, radius, panel, frame of reflection) → n_overlap (R,)`: disks rasterised into a per-frame count map (scatter-add), then gathered | nothing | ~2 per block → 0 |

### Decode and output

| today | pure core(s) | driver keeps | syncs: today → split |
|---|---|---|---|
| nvCOMP `Decoder.decode` (growing scratch buffers, status check inside) | `decode(packed, table, shuffle, params, workspace) → frames, status (B,), checksum_ok (B,)` | the codec plan (cached: constant), the workspace, raising on a bad status | 2 per batch → 1 |
| `cbf.decode` (raises inside) | `cbf_decode(stage, lens, count) → frames, count (F,), error (F,)` | raising on errors | 2 per batch → 1 |
| `DuckDBOffloader.write`, stream writer (about 11 copies per crystal; resolution and panel recomputed on the host) | none: the rows are the cores' tables | one device-to-host copy of the batch's tables, then vectorised row building (NumPy or Arrow) and append | ~11 per crystal → 1 per batch |
| B `calibrate_error_model` (SQL) | `error_model_features(reflections, n_bg, panel geometry) → y, v0, edge kind, band (R,)` at integration; `apply_error_model(v0, factors, gain) → err_a, err_b` | the run-level fit (`_fit`, `_factors`: NumPy, once per run) and the database update | per run, unchanged |

## Sync budget per batch after the split

| decision | syncs |
|---|---|
| decode status | 1 |
| peaks: any overflow | 1 (+ retries) |
| per lattice round: any frame left; first-match chunks | about 1 + 1 per chunk |
| predicted reflections: any overflow | 1 (+ retries) |
| rows copied out | 1 |

About 6–10 per batch, against several per frame and 15–30 per crystal today.

## Order

Each item is a pure-steps change with its own comparison against `main`, and
`pure-batched` takes it by merge.

1. **The candidate stage of indexing** (speculate and select;
   `refine_cells` with B's float64 kernel; `cell_check`). It has the most syncs
   per crystal and it unblocks A′3.
2. **Prediction and integration over the batch's crystals** (`predict`,
   `bright_map` / `enrichment`, `integrate`, `summaries`, `overlaps`). That is
   9.9 + 3.2 + 3.0 ms per PAL frame, and it is the B′ track.
3. **Peak finding with capacity and overflow** (A′2), with `score` on tensors.
4. **The noise models**: `noise_scan` on `main`, `frame_background` and the
   `fit_file` fold on the batched branch.
5. **Seeding over frames** and `same_lattice` / `peel`.
6. **Rows from batch tables.**

Each core comes first as its torch reference, vectorised and free of syncs:
that alone removes the per-item host round trips. The Triton kernels follow,
ordered by the profile.
