# Pure steps, many kernels

Draft for discussion, 2026-12-03. How probixi gets one PyTorch reference per
pipeline step and kernels behind it, with the control flow in plain Python
between steps.

Scope (decided 2026-12-03): kernels only where we can build and test them
here: **Triton on CUDA** (A100, GH200) and **Rust on CPU** (x86_64 and
aarch64). Metal on MPS is deferred; Macs run the torch reference. The design
keeps room for it.

Branches (decided 2026-12-03): this refactor is `pure-steps`, from upstream
`main` (1c73c79). The A + B·S error model and the batched pipeline are
reworked on top of it (§13). Their prototype, `batch-pipeline`, stays as it
is, to port from.

## 1. Where we are

On upstream `main`:

- One global switch, `probixi.kernels.select(name, supported)` with
  `Engine.AUTO / REFERENCE / ACCELERATED`. Each call site writes its own
  `supported` predicate (mostly `is_cuda`), so there is no room for a second
  backend kind, and nothing records which path ran.
- Fallbacks are silent. Orientation refinement takes the Triton kernel only if
  every frame of the batch has at most 128 peaks and 128 candidates; otherwise
  the whole batch goes to torch. On `batch-pipeline` that cap was 1024, and PAL
  still sent 8 % of its batches to torch for months. Only a profile found it.
  Other silent paths: blobs returns `None` past its caps, its 64-iteration
  label propagation can split long blobs unflagged, and `forward` uses its own
  predicate, outside the call-site pattern.
- Kernels take objects, not tensors: `blobs.extract(finder, …)`,
  `FusedScorer(finder)`, `noise.predict_maps(model, …)`. State moves between
  steps through mutable models and identity caches keyed by `tensor_key` on
  their owners (`_i32_cache`, the panel and radial caches, `PeakFinder._pred_cache`),
  and results are built by mutating `IndexResult`.
- The running noise model changes in place with every frame
  (`Probixi._update_noise` → `noise.update(frame)`).
- References differ from kernels in more than speed: `refine_cell`'s reference
  is torch float32 on the CPU, and its "kernel" (`kernels/refine_cell.py`,
  `refine_analytic`) is host NumPy that mixes float32 and float64. It is chosen
  on every device (`select("refine_cell", True)`).
- No golden data and no per-step benchmarks; kernel-vs-reference tests exist
  only for the two refinements.

## 2. Three layers

1. **Steps**: pure functions over tensors. Each has one torch reference and
   optional kernels with the same signature (Triton for CUDA, Rust for CPU).
2. **Driver**: plain Python that calls steps in order, holds every piece of
   state as explicit values, makes the control-flow decisions (batching,
   lattice rounds, retries) and syncs with the host on purpose, once per
   decision.
3. **Facade**: `Probixi`, `BatchProbixi` and the CLI keep their public API on
   top of the driver.

## 3. What a step is

1. **Pure.** Outputs depend only on the arguments. No globals, no mutation of
   arguments, no I/O, no cache with an observable effect. (Compiled kernels and
   constant tables derived from `Params` may be memoised; they are invisible.)
2. **Arguments**: dense tensors, `Ragged` tensors (§4), and one frozen `Params`
   (NamedTuple or frozen dataclass of Python scalars and tuples). `Params` is
   hashable, so kernels may specialise and compile on it.
3. **Returns** a NamedTuple of new tensors.
4. **No host syncs inside.** A step whose output size depends on the data
   takes a `capacity` and returns `count` and `overflow`; the driver decides
   what to do with an overflow (§5).
5. **An item axis** is declared: frames, peaks, candidates, crystals or
   reflections. Dispatch can then route single items to another backend.
6. **Repeatable within tolerance**: repeating a call on one backend gives
   results within the step's tolerances (§9). Bitwise determinism is not
   required; atomics and any reduction order are allowed.
7. **Precision is part of the contract**: the dtype the reference computes in.
   A backend may compute in another precision if it meets the tolerances. MPS
   has no float64, so a float64 step either meets them in float32 there or
   routes MPS to the CPU.
8. **The reference** is torch only and runs on cpu, cuda and mps. It is
   vectorised over items, since it is also every device's fallback; it favours
   clarity over speed, but has no per-item Python loops on hot steps.

A step definition:

```python
# probixi/steps/refine_cell/__init__.py
class Params(NamedTuple):
    dofs: tuple[tuple[float, ...], ...]  # the template's free cell parameters
    q_tolerance: float
    iters: int = 8
    edge_tolerance: float = 0.05
    angle_tolerance: float = math.radians(3.0)

class Out(NamedTuple):
    A: Tensor            # (C, 3, 3)
    hkl: Ragged          # (peaks of crystal c, 3) int64
    indexed: Ragged      # (peaks of crystal c,) bool
    rmsd: Tensor         # (C,)
    improved: Tensor     # (C,) bool
    dead: Tensor         # (C,) bool

refine_cell = Step(
    "refine_cell",
    items="crystals",
    reference="probixi.steps.refine_cell.reference:refine_cell",
    backends={
        "triton": "probixi.steps.refine_cell.triton",
        "rust": "probixi.steps.refine_cell.rust",
    },
    compare=dict(
        A=Close(symmetry="lattice"),   # rtol 1e-4, modulo the lattice's symmetry
        hkl=Ties("round"),             # may differ only where h is near k + 1/2
        indexed=Ties("q_tolerance"),   # only where |d| is near q_tolerance
        rmsd=Close(),
        improved=Ties("before"),       # only where after is near before
        dead=Ties("indexed"),          # follows the selection
    ),
)

# the call is the same whichever backend runs
out = refine_cell(A, q, hkl, indexed, wavelength, params)
```

A backend module provides the device it runs on, an availability check and an
admission check, besides the function:

```python
# probixi/steps/refine_cell/triton.py
DEVICE = "cuda"

def available() -> str | None:   # None, or why not (import, library, protocol)
    ...

def accepts(meta) -> Accept:     # host metadata only: shapes, dtypes, sizes
    return Accept.all()          # or Accept.items(mask, reason="over 8192 peaks")

def run(A, q, hkl, indexed, wavelength, params) -> Out:
    ...
```

`accepts` sees only what the host knows without a sync: shapes, dtypes,
devices and the host-side sizes of `Ragged` inputs. A kernel never refuses
inside `run`.

**No selection by size** (decided 2026-12-03). Only the plan, which comes from
the policy table and the device of the inputs, decides where work runs.
- `accepts` refuses only for what a kernel cannot be: another dtype, another
  device, inputs that need gradients. It never refuses because there are too
  many peaks, blobs or crystals.
- A kernel handles every size, looping over chunks where registers or shared
  memory run out.
- An output whose size depends on the data is handled by `capacity`, `count`
  and `overflow`. The driver retries on the same backend with more capacity.
- Driver code does not move small work to the CPU for speed. That works
  around launch-bound torch on the GPU, and the fix is a kernel.
- Caps that exist today are defects, listed in §13 with their fix.

## 4. Data conventions

- **Pixels**: dense stacks `(B, H, W)`, one batch of frames.
- **Ragged**: `Ragged(values, offsets)` for everything per frame, per
  candidate or per crystal; `values` is `(total, …)` and `offsets` is
  `(n + 1,)` int64 on the device. A `Ragged` built from known sizes also keeps
  them on the host (`sizes`), which is what `accepts` reads. A step's
  data-dependent `Ragged` output carries its sizes on the device only, and the
  driver fetches them in its one sync per decision.
- **Setup steps** turn run constants into tensors once per run or file (filter
  bank and its mask denominators, panel ids, the hkl box, the template's
  degrees of freedom). The driver passes them in; nothing caches them on an
  object.
- **Run state is values.** The calibration is a frozen `RunModel` of tensors
  and numbers. The running noise model is a `NoiseState` that a step folds
  frame by frame (state and frame in, new state out); nothing changes in
  place. Saving the state is `torch.save` of a dataclass.

## 5. The driver

Today's stream on `main`, a batch of frames at a time, with control flow in
Python and every arrow a step. The running noise model is a fold:

```python
def stream(batches: Iterator[Tensor], run: RunModel, noise: NoiseState) -> Iterator[Rows]:
    for frames in batches:                                     # decoded (B, H, W)
        blank = frame_level(frames, run.mask) < run.blank_floor     # sync: B booleans
        noise = noise_update(noise, frames[~blank], run.noise)      # state in, state out
        bg = noise_predict(noise, run.noise)                   # mean, var maps
        scale = frame_scale(frames, bg, run.scale)
        T = matched_filter(frames, bg.mean, bg.var, run.bank, run.mf)
        sc = pixel_score(frames, bg.mean, bg.var, run.bank, run.score)
        pk = find_peaks(T, sc, run.mask, run.blobs)            # Ragged over frames
        if pk.overflow.any():                                  # sync: overflowing frames
            pk = retry_peaks(pk, frames, T, sc, run)           #   rerun, larger capacity
        q = lift(pk.xy, run.geometry)
        xt = index_lattices(q, pk, run)
        refl = integrate(frames, bg, sc, xt, run)
        yield to_rows(pk, xt, refl)


def index_lattices(q, pk, run):
    live, found = pk.usable, []
    for _ in range(run.max_lattices):
        seeds = seed_orientations(q, pk.w, live, run.B_target, run.seed)
        orient = refine_orientations(seeds, q, pk.w, live, run.orient)
        cells = None
        for rank in range(run.cell_tries):                     # next candidate where
            cand = take_rank(orient, rank, unresolved=cells)   # the cell did not match
            cells = merge(cells, match_cells(refine_cells(cand, q, run.cell), run.target))
            if cells.resolved.all():                           # sync
                break
        new = drop_same(cells, found, run.same)
        if not new.any():                                      # sync: round is empty
            break
        found.append(new)
        live = peel(q, new.A, live, run.peel)
    return cat(found)
```

What changes against today:

- The in-place noise updates and the identity caches become explicit values:
  a `NoiseState`, and `mean`, `var` and `T` per batch of frames.
- Each step's inputs and outputs are tensors, so a kernel no longer reaches
  into a finder or a model.
- The control flow stays where it is today. Indexing and integration keep
  their per-frame and per-crystal loops in the driver; batching them across
  crystals is the batched pipeline's job (§13), not this refactor's.

The batched pipeline, stacked on this branch, replaces the running model by a
per-file fit (pass 1) and streams each file's frames against it:

```python
def stream_file(fb: FileBytes, run: RunModel) -> Iterator[Rows]:
    fit = fit_file(fb, run)                        # pass 1: a fold over sample batches
    for idx in fb.batches(run.batch):
        frames = decode(fb.data, fb.table, idx, run.decode)
        bg = frame_background(frames, fit.radial, run.mask, run.noise)
        ...                                        # as above
        refl = integrate(frames, bg, sc, xt, run)  # all crystals of the batch
        yield to_rows(pk, xt, refl)                # one device-to-host copy
```

There, syncs move from about 15–17 per crystal (integration), 4–6 per
candidate (cell matching) and about 17 per crystal (the DuckDB writer) to a
few per batch of frames, each one a visible decision in the driver.

Fusion stays possible. A backend may register a **composite step**, for example
`background_and_score`, whose reference is the composition of the steps it
replaces. The driver calls the composite when the policy allows it.

## 6. Environment and selection

Selection has three inputs, kept apart:

- **Environment**, `probixi.env`: what this process can run. Facts, discovered.
- **Policy** (§7): what we want. It cannot make an unavailable backend
  available.
- **Admission**, `accepts(meta)`: what a backend takes in this call.

### `probixi.env`

A snapshot of the machine and the installed backends, built on first access
through the package's lazy attributes, not at import: `import probixi` must not
import torch (`tests/test_cli_lazy_imports.py`), importing Triton or probing
CUDA costs seconds, and initialising CUDA in a parent that later forks breaks
the children (probixi's own workers spawn, but a user's code may fork). Cheap
facts are read when the snapshot is built; probes with a cost or side effects
run the first time a backend kind is asked about, and their result is kept.

```python
>>> probixi.env
Env(arch='aarch64', cpus=16, torch='2.13.0+cu126',
    cuda=(Cuda('NVIDIA GH200 120GB', capability=(9, 0), memory_gb=95),),
    triton='3.7.1', nvcomp='5.3.0', native=None, mps=False)
>>> probixi.env.why_not("rust")
'probixi_native is not installed'
```

| fact | how |
|---|---|
| `arch`, `torch`, versions | `platform`, `importlib.metadata`; no imports |
| `cpus` | `len(os.sched_getaffinity(0))`: the allocation, not the node |
| `cuda` | device count, name, capability, memory (initialises CUDA; on first use) |
| `triton` | import, then compile and run one trivial kernel per device once, which catches a missing `ptxas` or an unsupported capability |
| `nvcomp` | load the library, as `kernels/decode.library()` does |
| `native` | import `probixi_native`, check `PROTOCOL` and architecture |
| `mps` | today's `mps_is_usable()` probe |

`auto_device()` moves onto it (`env.default_device()`). The snapshot is
immutable. Tests replace it with `use_env(Env(...))`, which simulates a
machine without Triton, without the native module, or with MPS, without
monkeypatching torch (as `tests/test_device_auto.py` does now).
`env.describe()` goes into `RunStats` and the database metadata, so every
output records what produced it.

### The plan

For each (step, device type) the ordered list of usable backends is resolved
once and cached: the policy's order, restricted to backends registered for
that device and available in `env`. Each excluded backend keeps its reason.

```
>>> probixi.steps.plan("cuda")
decode            triton
frame_background  reference               (no kernel)
find_peaks        triton → reference
refine_cell       triton → reference
>>> probixi.steps.plan("cpu")
refine_cell       rust → reference
find_peaks        reference               (rust: probixi_native is not installed)
```

The CLI prints the same table (`probixi --backends-report`). The plan is
checked when a pipeline starts (`Probixi` construction): a registered kernel
that `env` makes unavailable on the run's device is a fallback (§7), so under
`error` the run fails there, with its reason, before any data is read. Each spawned worker builds its own `env` and plan and
reports them; a worker whose plan differs from its parent's is logged.

### Per call

`Step.__call__` walks the plan: `accepts(meta)` per backend, items refused go
to the next in line (`Ragged` and item-axis tensors are split and merged
generically from the declared item axis), the backend runs, and the call is
counted (§8). Every refused item is a fallback, handled by the fallback
policy (§7) before anything runs. The overhead stays at microseconds: the plan
is a cached list, and `accepts` reads only host metadata.

## 7. Policy

Two settings, kept apart: which backends to prefer, and what to do when work
cannot run where they say.

- `PROBIXI_BACKENDS`: `auto` (default: the plan's order) or `reference`, plus
  per-step overrides, e.g. `auto,integrate=reference`.
- `PROBIXI_FALLBACK`: `warn` (default) or `error`, plus per-step overrides,
  e.g. `warn,refine_orientations=error`.
- `use_backends(backends=..., fallback=...)`: both as a context manager (a
  ContextVar, as now). CLI `--backends` and `--fallback`, passed on to the
  workers.

**A fallback** is any work that leaves the backend or device the plan prefers:

1. items a kernel refuses (`accepts`), run by the next backend in line or the
   reference;
2. a kernel registered for the device that `env` says is unavailable there
   (Triton missing, the native module missing or of another protocol);
3. a move of data to another device in driver code (GPU to CPU, MPS to CPU for
   a float64 step). A backend runs on the device of its inputs, and the
   dispatcher never moves data; the driver may, but only through one helper,
   `steps.move(x, device, step=..., reason=...)`, which applies this policy.

Not a fallback: the reference on a device for which no kernel is registered,
and the reference chosen on purpose (`reference`, a per-step override, or
calibration, which runs under `reference` as `Probixi.calibrate` does now).

- `warn`: the work goes on. A warning is logged once per (step, backend,
  device, reason) per process, and every fallback item is counted (§8).
- `error`: `FallbackError`, naming the step, the backend, the device and the
  reason, raised before the work runs.

The old names stay as aliases, so tests and scripts keep working:
`Engine.AUTO` is `auto` with `warn`, `Engine.REFERENCE` is `reference`, and
`Engine.ACCELERATED` (and `strict`) is `auto` with `error`.

## 8. Telemetry, capture and replay

- **Counters** per (step, backend): calls, items, fallback items per
  (backend, device, reason), and optionally time (`PROBIXI_STEP_TIMING=1`
  synchronises around steps, as `bench/noise/profile2.py` does now). They go
  into `RunStats` per file and are summarised at the end of a run, with every
  fallback listed. With the default `warn`, PAL's orientation fallback would
  have been logged on its first batch.
- **Capture**: `PROBIXI_CAPTURE=DIR` with a step list and a sampling rate saves
  the arguments of real calls (and which backend ran) to `DIR/<step>/*.pt`.
  Because steps are pure, the arguments are the whole input.
- **Replay**: `probixi.steps.replay(DIR, step, backends=...)` runs captured
  calls through each backend and compares with the reference using the step's
  `compare` rules. This is the basis of the per-step validation (next design
  round) and of the per-step benchmark (time per call against size, per
  backend and device).

## 9. Tolerances

Honest tolerances are set from what matters and from what we measure, fixed
before a kernel is written, and reported as measured values, not only as pass or
fail. Bit-identical results are not a goal: GPU reduction order, fused
multiply-adds and float32 against float64 all move the last bits, and some
steps have several equally good answers.

Each output field gets one of four rules:

1. **Close** (floats): `rtol = 1e-4` by default, with an absolute floor scaled
   to the field, `atol = 1e-4 × RMS of the reference field in that call`, so
   values near zero (z-scores, residuals, background-subtracted intensities)
   are judged against the field's scale rather than against themselves. A
   field that needs a different tolerance says why in its contract.
2. **Exact** (values that cannot tie): sizes and offsets passed through,
   counts of input items, shapes.
3. **Ties** (discrete outputs decided by a float comparison: hkl rounding,
   inlier selection, accept or reject, ranking, pixels at a threshold, blob
   membership). Every disagreement must sit at a near-tie in the reference,
   within `1e-4` relative of its decision boundary (a fraction of ½ for hkl,
   `|d| = q_tolerance`, equal scores, value = threshold). A disagreement away
   from a boundary fails, whatever the rate. The tie rate is reported.
4. **Equivalent** (solutions with symmetry): an orientation matrix matches if
   `A ≈ A_ref · R` (Close) for some `R` in the lattice's point group or its
   indexing ambiguity, and its hkl are compared after applying the same `R`.
   Candidate lists are compared as sets of equivalent solutions by their
   quality (rmsd, indexed count, score), not by order or identity.

A step may compare only the part of its output that later steps can use
(`Step.compare_on`), and says so in its contract; the replay report then gives
the items compared of all. `refine_orientations` compares the eligible
candidates: those with at least `min_indexed` inliers in the reference's output
or in the backend's, the ones ranking can pick. An ineligible candidate is never
used, and with few inliers its float32 Adam trajectory can split at an hkl or
inlier tie, so it is not compared; one that is eligible in either output is,
so crossing the threshold in one only fails. Its loss history (all candidates)
is compared whole. Ranking still reads every candidate's rmsd for the tie-break
scale (the frame's largest rmsd), which this rule does not cover.

Some eligible candidates are themselves unstable: on the PAL records about 20 of
13,507 change beyond tolerance when the reference runs with q moved by one
float32 rounding step, and the CUDA reference, the CPU reference, Triton and
Rust each miss on a similar number, the same in their largest errors. bR has
none. So `refine_orientations` passes candidate by candidate where the reference
is stable (bR), and otherwise when a backend fails on no more eligible
candidates than the reference does against itself under that nudge
(`bench/capture/ro_stability.py`).

An item that differs legitimately (a tie, an equivalent solution) is counted
and dropped from the float comparisons downstream; the rest are compared as
usual. The replay report gives, per step and backend: items compared, the
maximum and 99th-percentile error of each field relative to its tolerance,
ties and equivalents found, and failures.

End to end, the gate is statistical: the stream databases of a backend and of
the reference agree as closely as two runs of the reference do (frames
indexed, crystals, matched reflections, intensities), and on a full data set
R_free and flat CC1/2 stay within the spread over merge seeds.

## 10. Backend kinds

**Triton (CUDA).** `steps/<step>/triton.py`. Compiled on first use; launch
configs scale with the problem (as `refine` now scales warps with peaks).
Fused multiply-adds and any reduction order are fine; the tolerances (§9) are
the only promise. No host syncs; a kernel that needs a size uses
`capacity` / `count` / `overflow`.

**Rust (CPU).** One crate, `probixi-native` (module `probixi_native`), built
like `torchsx-native`: PyO3 + maturin, abi3 wheels for linux x86_64 and
aarch64 (macOS later, if wanted), rayon, the GIL released for each call, a
`PROTOCOL` number checked on import. Portable code only (no `target-cpu`
flags), so one wheel runs on every node of an architecture; validated on both
architectures here. One Rust module per step (`native/src/steps/<step>.rs`); the Python
side (`steps/<step>/rust.py`) passes CPU tensors as numpy views without copies
and wraps the results with `torch.from_numpy`. Threads per call come from the
worker's share of the node (`PROBIXI_NATIVE_THREADS`). The wheel is an optional
dependency: without it the step falls back with reason "native module missing".
Built in this workspace by `env/build.sh venv`, as torchsx's crate is.

**Metal (MPS): deferred.** Not built until there is an Apple Silicon machine
to validate on. When it comes: `steps/<step>/metal.py` with the shader source
beside it, compiled through `torch.mps.compile_shader`, float32 only, the same
replay validation. Until then MPS runs the reference, which is why the
reference must stay correct and vectorised on MPS (probixi's CI runs on
macOS).

**Reference (torch).** `steps/<step>/reference.py`. It is the specification:
a kernel that disagrees with it is wrong, or the contract's tolerance is.

## 11. Package layout

```
probixi/steps/
    __init__.py         Step, Ragged, Accept, use_backends, report, replay
    _dispatch.py        policy, availability, admission, split and merge, counters
    _capture.py         capture and replay
    <step>/
        __init__.py     Params, Out, the Step object, compare rules
        reference.py
        triton.py       optional
        rust.py         optional, a thin wrapper over probixi_native
probixi/pipeline/       the driver: stream, index_lattices, integrate
native/                 the Rust crate probixi-native
    src/lib.rs          one registration line per step
    src/steps/<step>.rs
tests/steps/            per-step tests generated from Params, Out and compare
bench/steps/            replay-based per-step benchmarks
```

`probixi/kernels/` moves into `steps/` step by step; `probixi.kernels.select`
stays as a shim until the last call site is gone.

## 12. Steps

The steps of today's stream on `main`. Times are per PAL frame from the
`batch-pipeline` profile of 2026-12-03 (one worker on an A100, after the
orientation fix; that whole stream is 54 ms per frame). `main` has not been
profiled; it is slower where noted.

| step | in → out | items | now, on `main` | PAL ms/frame (`batch-pipeline`) |
|---|---|---|---|---|
| decode | file bytes, frame ids → frames (B,H,W) | frames | nvCOMP + Triton; h5py on the CPU otherwise | 0.4 |
| noise_update | NoiseState, frames → NoiseState | frames | torch + Triton (`noise`, `panel`); in place, identity caches | not comparable |
| noise_predict | NoiseState → mean, var | frames | torch + Triton (`predict_maps` takes the model) | not comparable |
| frame_scale | frames, mean, var → scale | frames | torch | not timed |
| matched_filter | frames, mean, var, bank → T | frames | torch | 3.0 |
| pixel_score | frames, mean, var, bank → z, log_bf, posterior, excess | frames | Triton `FusedScorer` (takes the finder) + torch | 4.7 |
| find_peaks (label + stats + filter) | T, scores, mask → peaks, Ragged over frames | frames | Triton `blobs` (caps; takes the finder) + torch | 4.1 |
| lift / project | positions ↔ q | peaks | Triton + torch | not timed |
| seed_orientations | q, w → candidates, Ragged over frames | frames | torch; 1 sync per frame | 3.6 |
| refine_orientations | candidates, q, w → A, hkl, indexed, scores | candidates | Triton if every frame of the batch has ≤ 128 peaks and candidates, else torch for the whole batch | 1.3 (cap 8192) |
| rank / take_rank | scores → order | candidates | Python | in match_cells |
| refine_cell | A, q, hkl, indexed → refined | crystals | host NumPy on every device; reference torch float32 on the CPU | 3.4 (Triton float64) |
| match_cells / drop_same / peel | A, target → accept; q → live | crystals | Python, CPU round trips | 1.3 with ranking |
| predict_reflections (+ mosaicity) | A, geometry → hkl, xy, q, Ragged over crystals | crystals | torch; about 5 syncs per crystal | 3.2 |
| integrate (enrichment, disks, summaries) | frames, maps, reflections → I, σ, background … | reflections | torch; about 10 syncs per crystal | 9.9 |
| disk_overlaps | positions, radii → shared pixels | reflections | torch | 3.0 |
| to_rows | crystal results → host columns | frames | about 17 small copies per crystal | 1.9 |

The stacked branch adds `fit_file` (pass 1: a fold over sample frames to a
`FileModel`, 13 s per PAL file on `batch-pipeline`) and `frame_background`
(the per-frame radial background, 10.3 ms per PAL frame), which replace
`noise_update` and `noise_predict`.

Calibration-only fits (EM on z, the threshold sweep, aperture choice,
camera length, profile stacking) stay reference-only; they run once and reuse
the production steps for everything else.

## 13. Migration

Decided 2026-12-03:

- **This refactor first, from upstream `main`.** The rule: **only a pure
  function can have kernels.** A function joins `steps/` when it is pure, and
  only then may a backend be registered for it. Impure code keeps calling its
  existing kernel through `kernels.select` until it is made pure.
- **No step needs every backend.** The plan lists the implementations that
  exist and are good enough; on CUDA Triton comes first, then the reference.
- **The A + B·S error model and the batched pipeline are reworked on top of
  this branch**, written as pure steps from the start. `batch-pipeline` is
  the prototype to port from (the claudlent-era numbers stay untrusted):
  - the per-reflection error model `err_a`, `err_b` (`io/errmodel.py`,
    upstream `error-model` 07aa0d9);
  - the per-file noise fit with a per-frame radial background
    (`radial_frame.py`) as `fit_file` and `frame_background`;
  - files as batches: the fetch pool and decoding on the device (`batch.py`,
    `io/fetch.py`, `io/device_file.py`);
  - indexing, then integration and overlaps, over all crystals of a batch
    (needs decision 4 in §15).
- **Kernel work on `batch-pipeline` that is not about batching** (d85fc52)
  comes to this branch as backends: the float64 Triton cell refinement, and
  orientation refinement up to 8192 peaks with oversized frames sent alone to
  the reference (per-item admission, §6).

Phases on this branch:

- **A. Framework.** `steps/` with `Step`, `Ragged`, `probixi.env`, plan,
  dispatch, policy, counters and capture. Register the functions that are
  already pure, with the implementations they have today: `lift` and
  `project` (forward projection), `refine_orientations` and `pair_cc`
  (ambiguity correlation). Their `reference.py` modules are thin adapters
  onto the torch code where it lives now; code moves into `steps/` when each
  function is next changed.
  - `refine_orientations` keeps `main`'s all-or-nothing rule (every frame of the
    batch within 128 peaks and candidates, else the whole batch goes to the
    reference), now as a counted, warned fallback, so that phase A can be
    compared with `main`. The rule itself goes with A′1.
  - CBF decode is not a step yet: its kernel raises on bad data inside the
    call and has no torch reference with its signature. It goes with decode
    (B5).
  - Cell refinement joins when its Triton kernel is ported, with a float64
    torch reference on the device. Until then it stays on `select`, because its
    host NumPy path runs for inputs on any device, which the contract does not
    allow.
  - `pair_cc` read its longest run on the host in both implementations (one
    sync per call, once per merge); fixed with its Rust kernel (no sync, float64
    sums on every backend).
  - Gate: the stream database of a 1000-frame bR file and a PAL file matches
    `main`'s as closely as two runs of `main` do (`bench/pure/stream_main.py`,
    `main`'s CLI with `max_lattices` 3; baselines `bench/pure/db/main_*`), and
    the step counters appear in the stream's `IndexStats.steps`. `main` has no
    `RunStats`; the batched pipeline's `RunStats` takes them when it comes.
- **A′. Kernels without caps.** On `main`, work is still chosen by size, or
  moved off the device for speed, in three places. Each is fixed by its Triton
  kernel, gated on its own:
  1. `refine_orientations`: the kernel holds a frame in registers, up to 128
     peaks and candidates, and one larger frame sends the whole batch to torch.
     On PAL that is every batch (2,515 of 2,604 frames on 2026-12-03). The
     kernel should loop over chunks of peaks and take every frame.
     `batch-pipeline` raised the cap to 8192 and sent larger frames alone to
     torch; that is not to be ported.
  2. `blobs` (peak finding): over 4096 foreground pixels, over 1024 blobs, or
     an oversized blob, and the frame silently goes to torch. This should be
     capacity, `count` and `overflow`, with the driver retrying on the kernel
     (B3).
  3. `refine_cell`: host NumPy for inputs on any device. The fix is the
     float64 Triton kernel of `batch-pipeline` (d85fc52, already chunked), with
     a float64 torch reference on the device. `batch-pipeline`'s host 3×3
     inverses (`cell_to_B`, `B_to_cell`, `predict`) are not to be ported; they
     become `inv_ex` on the device.
- **B. Pure references**, one function at a time in pipeline order, with the
  same gate after each; each one joins `steps/` with its existing kernel when
  it is done:
  1. the noise model as a fold (`noise_update`, `noise_predict`), no longer
     changed in place or read through identity caches;
  2. matched filter and score on tensors, not on the finder;
  3. peaks as `Ragged`, with `blobs` on tensors;
  4. `to_rows`;
  5. decode, with h5py's result as the reference.

  Defects found in the survey are fixed as their code is touched: the
  reference/kernel precision mismatch in cell refinement, the 128-peak
  all-or-nothing cap of orientation refinement, the blobs iteration cap,
  `forward`'s own predicate, and `_module` catching only `ImportError`.
- **C. Validation**: next design round. Captured calls from bR, C1C2, β2AR
  and PAL; `compare` rules per output; synthetic generators for edges
  (empty frames, caps, degenerate cells); benchmarks; acceptance thresholds.
- **D. Kernels by subagents**, ordered by the profile.

## 14. Subagents

- One subagent per (step, backend), in its own git worktree.
- It owns `steps/<step>/<backend>.py` and, for Rust, `native/src/steps/<step>.rs`.
  `Params`, `Out`, the reference and the dispatcher are frozen for it; a needed
  contract change comes back as a proposal.
- Accepted when the step's replay validation passes on every dataset's
  captures, the benchmark beats the reference at production sizes, `accepts`
  states every cap, and the end-to-end gate holds.
- Tolerances belong to the contract. A subagent cannot loosen them; it reports
  the measured errors, and if it thinks a rule is wrong it brings the cases.
- Shared files (`native/src/lib.rs`, `Cargo.toml`) take one line per step; I
  merge them.

## 15. Open decisions

Decided 2026-12-03: Triton and Rust (x86_64, aarch64) only; Metal deferred.

1. **Rust scope per step.** Every step, or the steps that dominate on CPU
   (decide from a CPU profile once the references are pure).
2. **Upstream.** This is a large refactor of a fork (`origin` HatPdotS,
   `upstream` ryan-odea). Coordinate with upstream first, or do it in the fork?
   Ryan's `claudlent`, `faster-calibration` and `error-model` are not in
   `main`. If they are merged upstream, this branch rebases onto them, and the
   sooner that happens the cheaper it is.
3. **Shared with torchsx?** torchsx gates its Triton code ad hoc. I would build
   `steps/` dependency-free inside probixi and extract it later if torchsx
   wants it.
4. **Integration semantics.** Batching integration across the crystals of a
   frame raises whether nearest-centre pixel ownership should span all
   crystals of a frame (today it is within one crystal). A behaviour change,
   to decide on its own.
