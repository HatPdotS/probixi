"""local_mean_var: the torch reference against the Triton (CUDA) and Rust (CPU)
kernels on synthetic residual stacks: one frame and many, (H, W) and
(B, H, W), a clip map shared by the frames and one per frame, no clip, a given
count and none, every radius case (no inner box, the centre pixel alone, inner
at or beyond outer, an annulus wider than the frame), masked and degenerate
inputs (everything masked, weights, NaN and infinities, strided views), empty
stacks, frames of 1 to 70 001 pixels a side and stacks beyond the Triton
kernel's scratch chunk.

Tolerances are the step's (docs/design/step-backends.md §9): mean and var
Close (rtol 1e-4, atol 1e-4 x the field's RMS). The measured errors, as a
fraction of the tolerance, are printed at the end (``-s``).
"""

from __future__ import annotations

import warnings
from typing import Optional

import pytest
import torch
import torch.nn.functional as F

from probixi import steps
from probixi.steps import FallbackWarning
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.local_mean_var import Params

CUDA = torch.cuda.is_available()
WHY_NOT_NATIVE = has("local_mean_var_f32")
STEP = steps.get("local_mean_var")

BACKENDS = [
    pytest.param("triton", "cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", "cpu", marks=pytest.mark.skipif(WHY_NOT_NATIVE is not None, reason=str(WHY_NOT_NATIVE))),
]
DTYPES = [torch.float32, torch.float64]

#: measured max error / tolerance: (backend, dtype, field) -> (value, case)
MEASURED: dict = {}


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


# -- the function as it was before the step: the reference must reproduce it ----------------


def _box_before(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius < 1:
        return x.clone()
    xb = x.view(1, 1, *x.shape) if x.ndim == 2 else x.unsqueeze(1)
    k = 2 * radius + 1
    t = F.conv2d(F.pad(xb, (0, 0, radius, radius)), torch.ones(1, 1, k, 1, dtype=x.dtype, device=x.device))
    t = F.conv2d(F.pad(t, (radius, radius, 0, 0)), torch.ones(1, 1, 1, k, dtype=x.dtype, device=x.device))
    return t.reshape(x.shape)


def _before(residual, mask, inner_radius, outer_radius, count=None, clip_hi=None):
    m = mask.to(residual.dtype)
    if clip_hi is not None:
        residual = torch.minimum(residual, clip_hi.to(residual.dtype))
    rm = residual * m
    rm2 = residual * rm
    so = _box_before(rm, outer_radius)
    s2o = _box_before(rm2, outer_radius)
    if inner_radius >= 1:
        si = _box_before(rm, inner_radius)
        s2i = _box_before(rm2, inner_radius)
    else:
        si = torch.zeros_like(so)
        s2i = torch.zeros_like(s2o)
    if count is None:
        co = _box_before(m, outer_radius)
        ci = _box_before(m, inner_radius) if inner_radius >= 1 else torch.zeros_like(co)
        count = (co - ci).clamp_min(1.0)
    mean = (so - si) / count
    ex2 = (s2o - s2i) / count
    return mean, (ex2 - mean * mean).clamp_min(0.0)


# -- synthetic inputs ------------------------------------------------------------------------


def _annulus_count(mask: torch.Tensor, params: Params, dtype) -> torch.Tensor:
    from probixi.peakfinding.peaks.neighborhood import annulus_count

    return annulus_count(mask, params.inner, params.outer, dtype)


def _make(
    B: Optional[int],
    H: int,
    W: int,
    *,
    seed: int = 0,
    level: float = 0.0,
    masked: float = 0.1,
    clip: str = "hw",
    count: bool = True,
    params: Params = Params(),
    dtype=torch.float64,
):
    """Residual (B, H, W) (or (H, W) for B None) of a background with level
    ``level``, sigma 1 to 5 over the frame, bright spots and a few streaks; a
    mask with ``masked`` of its pixels and a block off; clip 5 sigma."""
    g = torch.Generator().manual_seed(seed)
    shape = (H, W) if B is None else (B, H, W)
    sigma = 1.0 + 4.0 * torch.rand((H, W), generator=g, dtype=torch.float64)
    res = torch.randn(shape, generator=g, dtype=torch.float64) * sigma + level
    if res.numel():
        flat = res.view(-1)
        spots = torch.randint(0, flat.numel(), (max(1, flat.numel() // 200),), generator=g)
        flat[spots] += 200.0 * torch.rand(spots.numel(), generator=g, dtype=torch.float64)
    mask = torch.rand((H, W), generator=g) >= masked
    if H > 8 and W > 8:
        mask[H // 3 : H // 3 + 4, W // 4 : W // 4 + 6] = False
    if clip == "hw":
        clip_hi = 5.0 * sigma + level
    elif clip == "frames":
        clip_hi = (5.0 + torch.rand(shape, generator=g, dtype=torch.float64)) * sigma + level
    else:
        clip_hi = None
    cnt = _annulus_count(mask, params, dtype) if count else None
    clip_hi = None if clip_hi is None else clip_hi.to(dtype)
    return (res.to(dtype), mask, cnt, clip_hi, params)


CASES = {
    "typical": lambda dt: _make(3, 137, 211, dtype=dt),
    "count_none": lambda dt: _make(3, 137, 211, count=False, dtype=dt),
    "no_clip": lambda dt: _make(3, 64, 90, clip="none", dtype=dt),
    "clip_per_frame": lambda dt: _make(4, 70, 81, clip="frames", dtype=dt),
    "one_frame_hw": lambda dt: _make(None, 120, 99, dtype=dt),
    "one_frame_bhw": lambda dt: _make(1, 99, 120, count=False, dtype=dt),
    "offset_50": lambda dt: _make(2, 128, 128, level=50.0, dtype=dt),
    "offset_1000_no_clip": lambda dt: _make(2, 96, 96, level=1000.0, clip="none", dtype=dt),
    "no_inner": lambda dt: _make(2, 60, 70, params=Params(0, 9), count=False, dtype=dt),
    "centre_only": lambda dt: _make(2, 30, 40, params=Params(0, 0), count=False, dtype=dt),
    "negative_radii": lambda dt: _make(2, 30, 40, params=Params(-3, -2), count=False, dtype=dt),
    "inner_eq_outer": lambda dt: _make(2, 30, 40, params=Params(3, 3), count=False, dtype=dt),
    "inner_gt_outer": lambda dt: _make(2, 30, 40, params=Params(6, 2), count=False, dtype=dt),
    "outer_beyond_frame": lambda dt: _make(2, 31, 17, params=Params(4, 40), count=False, dtype=dt),
    "radius_1_2": lambda dt: _make(2, 50, 50, params=Params(1, 2), dtype=dt),
    "wide_annulus": lambda dt: _make(1, 200, 180, params=Params(10, 31), dtype=dt),
    "pixel_1x1": lambda dt: _make(3, 1, 1, count=False, dtype=dt),
    "row_1x7": lambda dt: _make(2, 1, 7, count=False, dtype=dt),
    "column_7x1": lambda dt: _make(2, 7, 1, count=False, dtype=dt),
    "frame_2x3": lambda dt: _make(2, 2, 3, dtype=dt),
    "wide_3x70001": lambda dt: _make(2, 3, 70001, dtype=dt),
    "tall_70001x3": lambda dt: _make(2, 70001, 3, count=False, dtype=dt),
    "many_frames": lambda dt: _make(1000, 9, 8, clip="frames", dtype=dt),
    "large": lambda dt: _make(3, 2500, 2300, dtype=dt),  # 17 M pixels: two scratch chunks
}


def _degenerate(name: str, dtype):
    res, mask, cnt, clip, params = _make(3, 61, 77, dtype=dtype, seed=5)
    if name == "all_masked":
        return res, torch.zeros_like(mask), None, clip, params
    if name == "all_masked_given_count":
        z = torch.zeros_like(mask)
        return res, z, _annulus_count(z, params, dtype), clip, params
    if name == "nothing_masked":
        return res, torch.ones_like(mask), None, clip, params
    if name == "weights":
        g = torch.Generator().manual_seed(9)
        return res, torch.rand(mask.shape, generator=g, dtype=dtype), None, clip, params
    if name == "nonfinite":
        res = res.clone()
        res[0, 10, 10] = float("nan")  # a valid pixel
        res[1, 20, 30] = float("inf")  # clipped to 5 sigma
        bad = (~mask).nonzero()[0]
        res[0, bad[0], bad[1]] = float("nan")  # a masked one: NaN * 0 is NaN, as in the reference
        clip = clip.clone()
        clip[50, 60] = float("nan")
        clip[5, 5] = float("inf")
        return res, mask, cnt, clip, params
    if name == "zero_count":
        cnt = cnt.clone()
        cnt[3:6, 3:9] = 0.0  # a given count is used as it is: x / 0
        return res, mask, cnt, clip, params
    if name == "strided":
        g = torch.Generator().manual_seed(2)
        big = torch.randn((3, 130, 160), generator=g, dtype=dtype)
        clip_t = 1.5 + torch.rand((80, 65), generator=g, dtype=dtype)
        mask_t = torch.rand((80, 65), generator=g) > 0.1
        return big[:, ::2, 1::2], mask_t.t(), None, clip_t.t(), params  # every input a strided view
    raise KeyError(name)


DEGENERATE = ["all_masked", "all_masked_given_count", "nothing_masked", "weights", "nonfinite", "zero_count"]


def _to(inputs, device):
    return tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs)


def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def _check(backend, device, dtype, case, inputs, out=None):
    """The kernel (or ``out``) against the reference: NaN and infinities at the
    same pixels, the finite values Close."""
    inputs = _to(inputs, device)
    ref = STEP.run("reference", *inputs)
    out = STEP.run(backend, *inputs) if out is None else out
    assert out.mean.shape == ref.mean.shape and out.var.shape == ref.var.shape
    assert out.mean.dtype == ref.mean.dtype == dtype and out.var.dtype == dtype
    assert out.mean.device == ref.mean.device
    for r, o in zip(ref, out):
        for where in (torch.isnan, torch.isposinf, torch.isneginf):
            assert torch.equal(where(r), where(o)), (case, where.__name__)
    res = compare(type(ref)(*map(_finite, ref)), type(out)(*map(_finite, out)), STEP.compare)
    for field in ("mean", "var"):
        key = (backend, str(dtype).replace("torch.", ""), field)
        got = res[field].get("max_of_tol", 0.0)
        if got >= MEASURED.get(key, (-1.0, ""))[0]:
            MEASURED[key] = (got, case)
    assert res["mean"]["failed"] == 0 and res["var"]["failed"] == 0, (case, res)
    return ref, out


# -- the reference ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", [c for c in CASES if c not in ("large", "wide_3x70001", "tall_70001x3")] + DEGENERATE)
def test_reference_reproduces_the_function_it_replaces(case, dtype):
    # the old conv2d sums, on the CPU: the same terms, added in another order at places
    inputs = CASES[case](dtype) if case in CASES else _degenerate(case, dtype)
    res, mask, cnt, clip, params = inputs
    before = _before(res, mask, params.inner, params.outer, count=cnt, clip_hi=clip)
    _check("before", "cpu", dtype, case, inputs, out=type(STEP.run("reference", *inputs))(*before))


def test_reference_takes_empty_stacks_and_checks_shapes():
    for shape in [(0, 5, 6), (2, 0, 6), (2, 5, 0), (0, 0)]:
        H, W = shape[-2:]
        res = torch.zeros(shape)
        out = STEP.run("reference", res, torch.ones((H, W), dtype=torch.bool), None, None, Params())
        assert out.mean.shape == shape and out.var.shape == shape
    res = torch.zeros((2, 5, 6))
    with pytest.raises(ValueError, match="mask"):
        STEP.run("reference", res, torch.ones((5, 7), dtype=torch.bool))
    with pytest.raises(ValueError, match="count"):
        STEP.run("reference", res, torch.ones((5, 6), dtype=torch.bool), torch.ones((6, 5)))
    with pytest.raises(ValueError, match="clip_hi"):
        STEP.run("reference", res, torch.ones((5, 6), dtype=torch.bool), None, torch.ones((3, 5, 6)))
    with pytest.raises(ValueError, match="residual"):
        STEP.run("reference", torch.zeros(4), torch.ones((5, 6), dtype=torch.bool))


def test_facade_keeps_the_old_signature():
    from probixi.peakfinding.peaks.neighborhood import local_mean_var

    res, mask, cnt, clip, params = CASES["typical"](torch.float32)
    mean, var = local_mean_var(res, mask, 4, 9, count=cnt, clip_hi=clip)
    ref = STEP.run("reference", res, mask, cnt, clip, params)
    assert compare(ref, type(ref)(mean, var), STEP.compare)["mean"]["failed"] == 0
    assert compare(ref, type(ref)(mean, var), STEP.compare)["var"]["failed"] == 0
    assert any(k.startswith("local_mean_var/") for k in steps.counters()["calls"])


def test_peak_finder_and_calibration_route_through_the_step():
    import sim

    from probixi.peakfinding.noise.calibrate import calibrate_noise, calibrate_threshold
    from probixi.peakfinding.noise.model import NoiseModel
    from probixi.peakfinding.peaks.peakfinder import PeakFinder

    shape = (96, 96)
    frames = [torch.from_numpy(f) for f in sim.simulate_noise_frames(shape, 20, background=100.0, noise_sigma=10.0, seed=1)]
    nm = NoiseModel(shape, mode="online")
    cal = calibrate_noise(nm, frames)
    finder = PeakFinder(nm)
    cal.apply(nm, finder)
    mark = steps.counters()
    finder.score(frames[0].float())
    finder.score_batch(torch.stack(frames[:3]).float())
    assert sum(v["calls"] for k, v in steps.since(mark)["calls"].items() if k.startswith("local_mean_var/")) == 2
    mark = steps.counters()
    calibrate_threshold(nm, frames[:2], target_noise_peaks=5.0, rng_seed=0)
    assert any(k.startswith("local_mean_var/") for k in steps.since(mark)["calls"])


# -- the kernels against the reference --------------------------------------------------------


@pytest.mark.parametrize("backend,device", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", list(CASES))
def test_kernel_matches_the_reference(backend, device, dtype, case):
    _check(backend, device, dtype, case, CASES[case](dtype))


@pytest.mark.parametrize("backend,device", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", DEGENERATE + ["strided"])
def test_kernel_matches_the_reference_on_degenerate_inputs(backend, device, dtype, case):
    _check(backend, device, dtype, case, _degenerate(case, dtype))


@pytest.mark.parametrize("backend,device", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_kernel_takes_empty_stacks(backend, device, dtype):
    for shape in [(0, 5, 6), (2, 0, 6), (2, 5, 0), (0, 3), (3, 0)]:
        H, W = shape[-2:]
        res = torch.zeros(shape, dtype=dtype, device=device)
        mask = torch.ones((H, W), dtype=torch.bool, device=device)
        out = STEP.run(backend, res, mask, None, torch.ones((H, W), dtype=dtype, device=device), Params())
        assert out.mean.shape == shape and out.var.shape == shape and out.mean.dtype == dtype


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clip", ["hw", "frames", "none"])
def test_triton_in_many_scratch_chunks(monkeypatch, dtype, clip):
    from probixi.steps.local_mean_var import triton as tk

    monkeypatch.setattr(tk, "WORK", 3000)  # a frame and a half per chunk: one frame per launch
    inputs = _make(7, 41, 73, clip=clip, dtype=dtype, count=clip != "none")
    _check("triton", "cuda", dtype, f"chunks_{clip}", inputs)
    monkeypatch.setattr(tk, "WORK", 3 * 41 * 73)  # three frames per launch, a short last one
    _check("triton", "cuda", dtype, f"chunks3_{clip}", inputs)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
def test_reference_on_cuda_matches_the_reference_on_the_cpu(dtype):
    for case in ("typical", "count_none", "offset_50", "clip_per_frame"):
        inputs = CASES[case](dtype)
        cpu = STEP.run("reference", *inputs)
        gpu = STEP.run("reference", *_to(inputs, "cuda"))
        res = compare(cpu, type(cpu)(*_to(tuple(gpu), "cpu")), STEP.compare)
        assert res["mean"]["failed"] == 0 and res["var"]["failed"] == 0, (case, res)


@pytest.mark.skipif(not CUDA or torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_triton_runs_on_a_second_device():
    _check("triton", "cuda:1", torch.float32, "second_device", CASES["typical"](torch.float32))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "reference"])
def test_no_host_sync_on_cuda(backend):
    inputs = _to(CASES["typical"](torch.float32), "cuda")
    no_count = inputs[:2] + (None,) + inputs[3:]
    STEP.run(backend, *inputs)
    STEP.run(backend, *no_count)  # compiled and warm
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        STEP.run(backend, *inputs)
        STEP.run(backend, *no_count)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("backend,device", BACKENDS)
def test_dispatch_runs_the_kernel_and_falls_back_for_gradients(backend, device):
    res, mask, cnt, clip, params = _to(CASES["typical"](torch.float32), device)
    out = STEP(res, mask, cnt, clip, params)
    assert f"local_mean_var/{backend}" in steps.counters()["calls"]
    ref = STEP.run("reference", res, mask, cnt, clip, params)
    assert compare(ref, out, STEP.compare)["var"]["failed"] == 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        STEP(res.clone().requires_grad_(), mask, cnt, clip, params)
    assert any(issubclass(w.category, FallbackWarning) for w in caught)
    assert "local_mean_var/reference" in steps.counters()["calls"]
    assert STEP.run(backend, res, mask, cnt, clip, params).mean.device.type == torch.device(device).type


def test_zz_report_measured_errors():
    """Print the largest error of each backend, dtype and field (run with -s)."""
    for (backend, dtype, field), (value, case) in sorted(MEASURED.items()):
        print(f"MEASURED {backend:<7} {dtype:<8} {field:<5} max {value:.4g} of tol ({case})")
