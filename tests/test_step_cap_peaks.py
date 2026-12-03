"""cap_peaks: the torch reference against the old ``Indexer._cap_peak_data``
and an independent sort, and the Triton (CUDA) and Rust (CPU) kernels against
the reference, on synthetic frames: no frame, empty frames, one peak, frames at
and around the cap, cap 0, a cap above every frame, no cap, no intensities,
missing fields, ties, NaN, infinities and signed zeros among the intensities,
float16 to float64 intensities, fields of any dtype and trailing shape,
strided fields, thousands of frames, and frames of hundreds of thousands of
peaks. On merlin the recorded calls of bR and PAL are also run with caps.

Outputs are copies of input rows, so every backend must give them bit for bit
(rule ``Same``: equal values, the same sign of zero, NaN in the same places;
step-backends.md §9 Exact). The measured errors are printed at the end (run
with ``-s``).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from probixi import steps
from probixi._env import Env, use_env
from probixi.steps import FallbackWarning, Ragged, use_backends
from probixi.steps._capture import Close
from probixi.steps._native import has
from probixi.steps.cap_peaks import FIELDS, STEP, Out, Params, Same, cap_frames, offsets_of
from probixi.steps.cap_peaks import replay as adapters

CUDA = torch.cuda.is_available()
RUST = has("cap_peaks_f32") is None
MPS = torch.backends.mps.is_available()
KERNELS = [
    pytest.param("triton", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", marks=pytest.mark.skipif(not RUST, reason=str(has("cap_peaks_f32")))),
]
BACKENDS = [pytest.param("reference"), *KERNELS]
DEVICE = {"triton": "cuda", "rust": "cpu", "reference": "cpu"}

#: measured comparisons, printed by the last test: (case, backend) -> counts
MEASURED: dict = {}


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


# -- the old method and an independent oracle --------------------------------------------


def old_cap(frame, cap):
    """``Indexer._cap_peak_data`` before the step, on one frame."""
    positions, intensities = frame[0], frame[1]
    if cap is None or len(positions) <= cap:
        return tuple(frame)
    keep = intensities.topk(cap).indices if intensities is not None else torch.arange(cap, device=positions.device)
    return tuple(v[keep] if v is not None else None for v in frame)


def oracle(frame, cap):
    """The step's contract by a Python sort: brightest first, NaN first of all,
    equal intensities (-0.0 and 0.0 among them) in peak order."""
    positions, intensities = frame[0], frame[1]
    n = len(positions)
    if cap is None or n <= cap:
        keep = list(range(n))
    elif intensities is None:
        keep = list(range(cap))
    else:
        vals = intensities.detach().double().cpu().tolist()
        keep = sorted(range(n), key=lambda j: (0, 0.0, j) if math.isnan(vals[j]) else (1, -vals[j], j))[:cap]
    idx = torch.tensor(keep, dtype=torch.long, device=positions.device)
    return tuple(None if v is None else v[idx] for v in frame)


# -- inputs ---------------------------------------------------------------------------


def make_frames(sizes, *, seed=0, dtype=torch.float32, key_dtype=None, present=FIELDS, special=0.0, ties=False,
                device="cpu"):
    """Peaks as the finder gives them: positions (n, 2) in pixels, intensities
    log-normal (distinct unless ``ties``, which rounds them to a few levels),
    sigmas, posteriors, background sums, pixel and masked-pixel counts. A
    fraction ``special`` of the intensities is NaN, +-inf, 0.0 or -0.0."""
    g = torch.Generator().manual_seed(seed)
    frames = []
    for n in sizes:
        pos = torch.rand((n, 2), generator=g, dtype=torch.float64) * 1024.0
        inten = torch.randn(n, generator=g, dtype=torch.float64).mul(1.5).exp() * 100.0
        if ties:
            inten = torch.round(inten.log2()) * 10.0
        if special:
            pick = torch.rand(n, generator=g) < special
            choice = torch.randint(0, 5, (n,), generator=g)
            values = torch.tensor([math.nan, math.inf, -math.inf, 0.0, -0.0], dtype=torch.float64)
            inten = torch.where(pick, values[choice], inten)
        fields = dict(
            positions=pos,
            intensities=inten.to(key_dtype or dtype),
            sigmas=inten.abs().sqrt(),
            weights=torch.rand(n, generator=g, dtype=torch.float64),
            peak_bg=torch.randn(n, generator=g, dtype=torch.float64) * 50.0,
            peak_npix=torch.randint(1, 60, (n,), generator=g).double(),
            peak_nmask=torch.randint(0, 3, (n,), generator=g).double(),
        )
        frames.append(tuple(
            None if name not in present
            else (t if name == "intensities" else t.to(dtype)).to(device)
            for name, t in fields.items()
        ))
    return frames


def pack(frames, n_fields=len(FIELDS), device=None):
    """The step's arguments for ``frames`` (Ragged per field, host sizes)."""
    out = []
    for j in range(n_fields):
        runs = [f[j] for f in frames]
        if frames and runs[0] is None:
            out.append(None)
            continue
        values = torch.cat(runs) if runs else torch.empty((0, 2), device=device or "cpu")
        sizes = [len(r) for r in runs]
        out.append(Ragged(values, offsets_of(sizes, values.device), sizes))
    return out


def same(ref: Out, out: Out) -> dict:
    """Per field: values compared and failures (rule Same), with the runs."""
    assert isinstance(out, Out)
    report = {}
    for name in FIELDS:
        r, o = getattr(ref, name), getattr(out, name)
        assert (r is None) == (o is None), name
        if r is None:
            continue
        assert o.sizes == r.sizes, name
        assert torch.equal(o.offsets.cpu(), r.offsets.cpu()), name
        assert o.values.device == r.values.device, name
        res = Same()(r.values.cpu(), o.values.cpu())
        report[name] = res
    return report


def record(case, backend, report):
    acc = MEASURED.setdefault((case, backend), dict(calls=0, n=0, failed=0))
    acc["calls"] += 1
    for res in report.values():
        acc["n"] += res["n"]
        acc["failed"] += res["failed"]


def assert_same(ref, out, case="", backend=""):
    report = same(ref, out)
    record(case, backend, report)
    bad = {k: v for k, v in report.items() if v["failed"]}
    assert not bad, bad


def equal_frames(a, b):
    for x, y in zip(a, b):
        assert (x is None) == (y is None)
        if x is not None:
            assert Same()(y.cpu(), x.cpu())["failed"] == 0


def run(backend, frames, cap, device=None):
    device = device or DEVICE[backend]
    args = pack([tuple(None if t is None else t.to(device) for t in f) for f in frames], device=device)
    return STEP.run(backend, *args, Params(cap))


# -- the reference ------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cap", [None, 0, 1, 6, 49, 50, 51, 200, 10**9])
def test_reference_matches_the_old_method(cap, dtype):
    frames = make_frames([0, 1, 6, 50, 51, 200, 3, 49], seed=1, dtype=dtype)
    got = cap_frames(frames, cap, call=lambda *a: STEP.run("reference", *a))
    for f, g in zip(frames, got):
        equal_frames(old_cap(f, cap), g)
        equal_frames(oracle(f, cap), g)


@pytest.mark.parametrize("key_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("cap", [0, 1, 5, 30])
def test_reference_ranks_ties_nan_infinities_and_signed_zeros_like_a_stable_sort(cap, key_dtype):
    frames = make_frames([40, 7, 33, 0, 90], seed=2, key_dtype=key_dtype, special=0.3, ties=True)
    got = cap_frames(frames, cap, call=lambda *a: STEP.run("reference", *a))
    for f, g in zip(frames, got):
        equal_frames(oracle(f, cap), g)


def test_reference_without_intensities_keeps_the_first_peaks():
    frames = make_frames([10, 3, 0, 8], present=("positions", "sigmas", "peak_nmask"))
    got = cap_frames(frames, 4, call=lambda *a: STEP.run("reference", *a))
    for f, g in zip(frames, got):
        equal_frames(old_cap(f, 4), g)
        assert g[1] is None and g[3] is None


def test_frames_are_independent():
    frames = make_frames([5, 80, 0, 13, 300, 2], seed=3, special=0.1, ties=True)
    together = STEP.run("reference", *pack(frames), Params(12))
    for k, f in enumerate(frames):
        alone = STEP.run("reference", *pack([f]), Params(12))
        for name in FIELDS:
            assert Same()(getattr(together, name).runs()[k], getattr(alone, name).values)["failed"] == 0


def test_no_cap_and_no_frame_over_it_give_the_inputs_back():
    frames = make_frames([4, 9, 0])
    args = pack(frames)
    for cap in (None, 9, 10**6):
        out = STEP.run("reference", *args, Params(cap))
        assert all(o is a for o, a in zip(out, args))
    # sizes on the device only: fine while the whole batch fits under the cap
    dev = [None if a is None else Ragged(a.values, a.offsets) for a in args]
    assert STEP.run("reference", *dev, Params(13)).positions is dev[0]
    with pytest.raises(ValueError, match="host"):
        STEP.run("reference", *dev, Params(8))


@pytest.mark.parametrize("cap", [-1, True, 2.5, "3"])
def test_caps_the_step_does_not_take(cap):
    with pytest.raises(ValueError, match="cap"):
        STEP.run("reference", *pack(make_frames([3])), Params(cap))


def test_fields_must_share_the_runs_of_positions():
    frames = make_frames([3, 4])
    args = pack(frames)
    args[2] = Ragged.from_list([frames[0][2], frames[1][2][:3], frames[1][2][:1]])
    with pytest.raises(ValueError, match="sigmas"):
        STEP.run("reference", *args, Params(2))
    args = pack(frames)
    args[0] = frames[0][0]
    with pytest.raises(TypeError, match="Ragged"):
        STEP.run("reference", *args, Params(2))


def test_reference_keeps_gradients():
    frames = make_frames([12, 5])
    args = pack(frames)
    args[2] = Ragged(args[2].values.clone().requires_grad_(), args[2].offsets, args[2].sizes)
    out = STEP.run("reference", *args, Params(4))
    out.sigmas.values.sum().backward()
    assert int(args[2].values.grad.sum()) == 8


@pytest.mark.skipif(not MPS, reason="needs MPS")
def test_reference_runs_on_mps():
    frames = make_frames([0, 30, 200, 7], seed=4, special=0.2, ties=True)
    cpu = run("reference", frames, 16, device="cpu")
    mps = run("reference", frames, 16, device="mps")
    assert_same(cpu, Out(*(None if r is None else Ragged(r.values.cpu(), r.offsets.cpu(), r.sizes) for r in mps)),
                "mps vs cpu", "reference")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_reference_on_cuda_matches_the_cpu():
    frames = make_frames([0, 30, 2000, 7, 513], seed=5, special=0.2, ties=True)
    cpu = run("reference", frames, 16, device="cpu")
    gpu = run("reference", frames, 16, device="cuda")
    assert_same(cpu, Out(*(None if r is None else Ragged(r.values.cpu(), r.offsets.cpu(), r.sizes) for r in gpu)),
                "cuda vs cpu", "reference")


# -- the kernels against the reference ------------------------------------------------------

#: name -> (frames, caps)
CASES = {
    "no frame": (lambda: make_frames([]), [None, 0, 5]),
    "empty frames": (lambda: make_frames([0, 0, 0]), [0, 3]),
    "one peak": (lambda: make_frames([1]), [0, 1]),
    "one frame": (lambda: make_frames([40], seed=6), [0, 1, 39, 40]),
    "around the cap": (lambda: make_frames([0, 7, 8, 9, 1, 16, 8], seed=7), [0, 1, 7, 8, 9]),
    "ties and specials": (lambda: make_frames([40, 7, 33, 0, 90, 129, 64], seed=8, special=0.3, ties=True), [0, 1, 5, 30, 64]),
    "float64": (lambda: make_frames([300, 4, 77], seed=9, dtype=torch.float64, special=0.05), [3, 76]),
    "float16 intensities": (lambda: make_frames([300, 40], seed=10, key_dtype=torch.float16, ties=True), [3, 39]),
    "bfloat16 intensities": (lambda: make_frames([300, 40], seed=11, key_dtype=torch.bfloat16, special=0.1), [3, 39]),
    "no intensities": (lambda: make_frames([10, 3, 0, 8], present=("positions", "sigmas", "peak_nmask")), [0, 4]),
    "positions only": (lambda: make_frames([10, 3, 0, 8], present=("positions",)), [2]),
    "intensities only": (lambda: make_frames([10, 3, 0, 8], seed=12, present=("positions", "intensities")), [2]),
    "many frames": (lambda: make_frames(torch.randint(0, 400, (3000,), generator=torch.Generator().manual_seed(13)).tolist(),
                                        seed=13, special=0.01), [0, 6, 64, 399]),
    "one huge frame": (lambda: make_frames([400_000], seed=14, special=0.001), [0, 1, 2000, 399_999]),
    "huge frames among small": (lambda: make_frames([3, 150_000, 0, 9, 70_000, 1], seed=15, ties=True), [8, 5000]),
}


def _case(name):
    make, caps = CASES[name]
    return make(), caps


@pytest.mark.parametrize("backend", KERNELS)
@pytest.mark.parametrize("name", list(CASES))
def test_kernels_match_the_reference(backend, name):
    frames, caps = _case(name)
    for cap in caps:
        ref = run("reference", frames, cap, device=DEVICE[backend])
        out = run(backend, frames, cap)
        assert_same(ref, out, name, backend)
        if sum(len(f[0]) for f in frames) <= 2000:
            for k, f in enumerate(frames):
                for j, name_ in enumerate(FIELDS):
                    if f[j] is not None:
                        assert Same()(oracle(f, cap)[j], getattr(out, name_).runs()[k].cpu())["failed"] == 0


@pytest.mark.parametrize("backend", KERNELS)
def test_kernels_copy_fields_of_any_dtype_and_shape(backend):
    g = torch.Generator().manual_seed(16)
    sizes = [17, 0, 60, 5]
    frames = []
    for n in sizes:
        inten = torch.randn(n, generator=g)
        frames.append((
            torch.randn((n, 3, 2), generator=g, dtype=torch.float64),  # wider rows
            inten,
            torch.randint(-5, 5, (n,), generator=g, dtype=torch.int64),
            torch.rand(n, generator=g) > 0.5,  # bool
            torch.randint(0, 255, (n, 3), generator=g).to(torch.uint8),
            torch.randn(n, generator=g, dtype=torch.complex128),
            torch.randn(n, generator=g).to(torch.bfloat16),
        ))
    for cap in (0, 4, 59):
        assert_same(run("reference", frames, cap, device=DEVICE[backend]), run(backend, frames, cap), "dtypes", backend)


@pytest.mark.parametrize("backend", KERNELS)
def test_kernels_take_strided_fields(backend):
    device = DEVICE[backend]
    frames = make_frames([30, 12, 0, 55], seed=17, device=device)
    args = pack(frames)
    wide = torch.randn((args[0].values.shape[0], 4), device=device)
    args[0] = Ragged(wide[:, ::2], args[0].offsets, args[0].sizes)  # positions, not contiguous
    args[3] = Ragged(wide[:, 1], args[3].offsets, args[3].sizes)
    ref = STEP.run("reference", *args, Params(10))
    assert_same(ref, STEP.run(backend, *args, Params(10)), "strided", backend)


@pytest.mark.parametrize("backend", KERNELS)
def test_kernels_give_the_inputs_back_without_work(backend):
    args = pack(make_frames([4, 9, 0], device=DEVICE[backend]))
    for cap in (None, 9):
        out = STEP.run(backend, *args, Params(cap))
        assert all(o is a for o, a in zip(out, args))


@pytest.mark.parametrize("backend", KERNELS)
def test_dispatch_runs_the_kernel_and_counts_it(backend):
    device = DEVICE[backend]
    frames = make_frames([30, 12, 0, 55], seed=18, device=device)
    with use_env(Env()):  # this machine
        out = STEP(*pack(frames), Params(10))
        assert f"cap_peaks/{backend}" in steps.counters()["calls"]
        assert steps.counters()["calls"][f"cap_peaks/{backend}"]["items"] == 4
        assert_same(STEP.run("reference", *pack(frames), Params(10)), out, "dispatch", backend)
        # integer intensities: the kernel refuses them, the reference takes them
        ints = [(f[0], f[1].round().long(), *f[2:]) for f in frames]
        with pytest.warns(FallbackWarning, match="floating-point intensities"):
            out = STEP(*pack(ints), Params(10))
        assert_same(STEP.run("reference", *pack(ints), Params(10)), out, "dispatch, int intensities", backend)
        with use_backends(fallback="error"), pytest.raises(steps.FallbackError):
            STEP(*pack(ints), Params(10))


@pytest.mark.parametrize("backend", KERNELS)
def test_kernels_refuse_gradients(backend):
    args = pack(make_frames([12, 5], device=DEVICE[backend]))
    args[2] = Ragged(args[2].values.clone().requires_grad_(), args[2].offsets, args[2].sizes)
    module = __import__(STEP.backends[backend], fromlist=["accepts"])
    acc = module.accepts(*args, Params(4))
    assert acc.mask is False and "gradients" in acc.reason


def test_rust_falls_back_without_the_native_module():
    frames = make_frames([30, 12], seed=19)
    with use_env(Env(native="probixi_native is not installed")):
        with pytest.warns(FallbackWarning, match="not installed"):
            out = STEP(*pack(frames), Params(10))
    assert "cap_peaks/reference" in steps.counters()["calls"]
    assert_same(STEP.run("reference", *pack(frames), Params(10)), out, "no native module", "reference")


# -- the pipeline's call sites ------------------------------------------------------------------


def test_the_indexer_caps_through_the_step(geometry_dict, cell):
    from probixi.indexer.indexer import Indexer, SeedConfig

    idxr = Indexer(geometry_dict, cell, seed=SeedConfig(max_index_peaks=6))
    frames = make_frames([10, 4, 0, 6, 7, 30], seed=20)
    by_frame = {100 + k: f for k, f in enumerate(frames)}
    got = idxr._cap_frames({i: f[0] for i, f in by_frame.items()},
                           *({i: f[j] for i, f in by_frame.items()} for j in range(1, 7)))
    assert list(got) == list(by_frame)
    for i, f in by_frame.items():
        equal_frames(old_cap(f, 6), got[i])
        equal_frames(old_cap(f, 6), idxr._cap_peak_data(*f))
    assert steps.counters()["calls"]  # the step ran
    assert any(k.startswith("cap_peaks/") for k in steps.counters()["calls"])
    # a frame without some fields goes through with the rest of its layout
    got = idxr._cap_frames({0: frames[0][0], 1: frames[1][0]}, {0: frames[0][1]})
    equal_frames(old_cap((frames[0][0], frames[0][1], *[None] * 5), 6), got[0])
    equal_frames(old_cap((frames[1][0], *[None] * 6), 6), got[1])
    # no cap: every array comes back as it was
    idxr = Indexer(geometry_dict, cell)
    got = idxr._cap_peak_data(*frames[5])
    equal_frames(frames[5], got)


# -- replay -------------------------------------------------------------------------------------


def test_replay_adapters_give_the_recorded_form():
    frame = make_frames([40], seed=21)[0]
    kwargs = dict(zip(FIELDS, frame), cap=None)
    kwargs["peak_nmask"] = None
    for adapter in (adapters.cap_peaks_reference, adapters.with_cap("reference", 7)):
        out = adapter(**kwargs)
        assert isinstance(out, tuple) and len(out) == 7 and out[6] is None
    equal_frames(frame[:6], adapters.cap_peaks_reference(**kwargs)[:6])
    equal_frames(old_cap((*frame[:6], None), 7), adapters.with_cap("reference", 7)(**kwargs))


CAPTURE = Path(__file__).resolve().parents[3] / "bench" / "capture" / "main"
SETS = ("02_br_sls", "07_pal_swissfel")


@pytest.mark.skipif(not CAPTURE.is_dir(), reason=f"no recorded calls at {CAPTURE}")
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dataset", SETS)
def test_recorded_calls_with_caps(dataset, backend):
    """The recorded frames of bR and PAL, capped (the runs used no cap): one
    frame at a time against the old method, and all frames in one call against
    the reference."""
    files = sorted((CAPTURE / dataset / "cap_peaks").glob("*.pt"))
    if not files:
        pytest.skip(f"no records in {CAPTURE / dataset}")
    device = "cuda" if backend == "triton" else "cpu"
    frames = []
    for path in files:
        rec = torch.load(path, weights_only=False)
        frame = tuple(None if rec["kwargs"].get(k) is None else rec["kwargs"][k].to(device) for k in FIELDS)
        frames.append(frame)
        n = len(frame[0])
        for cap in sorted({0, 1, 6, n // 2, max(n - 1, 0)}):
            got = adapters.with_cap(backend, cap)(**dict(zip(FIELDS, frame)))
            equal_frames(oracle(frame, cap), got)
            inten = frame[1]
            if inten is not None and n > cap > 0 and torch.unique(inten).numel() == n:
                equal_frames(old_cap(frame, cap), got)
    for cap in (1, 6, 20, 80):
        ref = run("reference", frames, cap, device=device)
        out = run(backend, frames, cap, device=device)
        assert_same(ref, out, f"recorded {dataset}", backend)
        # floats also by Close, for the record: 0 here
        for name in FIELDS:
            r = getattr(ref, name)
            if r is not None and r.values.is_floating_point():
                res = Close()(r.values.cpu(), getattr(out, name).values.cpu())
                assert res["failed"] == 0 and res["max_of_tol"] == 0.0, (name, res)


def test_zz_report_measured_errors():
    """Every comparison made above: values compared, failures (Same: exact)."""
    for (case, backend), acc in sorted(MEASURED.items()):
        print(f"cap_peaks {backend:<9} {case:<26} calls {acc['calls']:>3}  values {acc['n']:>10}  failed {acc['failed']}")
    assert all(acc["failed"] == 0 for acc in MEASURED.values())
