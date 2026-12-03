"""The step smooth_logits: the reference against the definition (a dense
float64 correlation, reflect-padded) and against the function it replaces,
the Triton and Rust kernels against the reference on synthetic stacks with
their edge cases, dispatch, and PeakFinder's torch path through the step.

Errors are measured with the step's Close rule (rtol 1e-4, atol 1e-4 x the
reference field's RMS) and printed as a fraction of the tolerance (pytest -s).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from probixi import steps
from probixi._env import Env, use_env
from probixi.peakfinding.peaks.neighborhood import (
    _sep_correlate,
    _separable_1d,
    gaussian_kernel_2d,
    mask_denominator,
    smooth_logits,
    smooth_logits_batch,
)
from probixi.steps import FallbackWarning, use_backends
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.smooth_logits import Out

CUDA = torch.cuda.is_available()
NATIVE = has("smooth_logits_f32") is None
STEP = steps.get("smooth_logits")
LOG_PRIOR = -6.9  # log prior odds of a peak pixel, about PeakFinder's
KAPPA = 3.0


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def dense_den(mask, kernel):
    """mask_denominator for every size: sum of the kernel over the valid
    pixels of the window, reflect-padded as numpy does (repeatedly for small
    frames), at least 1e-12."""
    k = kernel.shape[0]
    p = k // 2
    mp = np.pad(mask.cpu().numpy().astype(np.float64), p, mode="reflect")
    K = kernel.detach().cpu().double().numpy()
    H, W = mask.shape
    out = np.zeros((H, W))
    for i in range(k):
        for j in range(k):
            out += K[i, j] * mp[i : i + H, j : j + W]
    return torch.from_numpy(np.maximum(out, 1e-12))


def make(shape, size=5, sigma=1.0, dtype=torch.float32, device="cpu", valid=0.9, seed=0, spots=20):
    """Log odds as PeakFinder builds them (the log prior odds plus a log Bayes
    factor on upward pixels, bright spots); a random mask with ``valid`` of the
    pixels (None: no mask), the kernel and its denominator."""
    gen = torch.Generator().manual_seed(seed)
    H, W = shape[-2:]
    z = torch.randn(shape, generator=gen, dtype=torch.float64)
    if z.numel() and spots:
        flat = z.view(-1)
        idx = torch.randint(0, flat.numel(), (spots,), generator=gen)
        flat[idx] += 30.0 * torch.rand(spots, generator=gen, dtype=torch.float64)
    log_bf = torch.where(z > 0, -math.log(KAPPA) + 0.5 * z * z * (1 - 1 / KAPPA**2), 0.0)
    logits = (log_bf + LOG_PRIOR).to(dtype)
    k = gaussian_kernel_2d(size, sigma, dtype=torch.float32)
    if valid is None:
        mask = den = None
    else:
        mask = torch.rand((H, W), generator=gen) < valid
        if H == 0 or W == 0:
            den = torch.zeros((H, W))
        elif min(H, W) > size // 2:
            den = mask_denominator(mask, k)
        else:  # F.pad(mode="reflect") refuses frames this small
            den = dense_den(mask, k).float()
        mask, den = mask.to(device), den.to(device)
    return logits.to(device), k.to(device), mask, den


def dense(logits, kernel, mask=None, den=None):
    """The definition, in float64 on the CPU: the window's sum of
    outer(a, a) m logits, reflect-padded as numpy does, over den."""
    x = logits.detach().cpu().double()
    a = _separable_1d(kernel.detach().cpu()).to(logits.dtype).double()  # the step's taps
    K = torch.outer(a, a).numpy()
    if mask is not None:
        x = x * mask.cpu().double()
    k = K.shape[0]
    p = k // 2
    shape = x.shape
    x3 = x.reshape(-1, *shape[-2:]).numpy()
    H, W = shape[-2:]
    out = np.zeros_like(x3)
    if x3.size:
        xp = np.pad(x3, ((0, 0), (p, p), (p, p)), mode="reflect")
        for i in range(k):
            for j in range(k):
                out += K[i, j] * xp[:, i : i + H, j : j + W]
    out = torch.from_numpy(out).reshape(shape)
    if mask is not None:
        out = out / den.cpu().to(logits.dtype).double()
    return out


def old_smooth_logits(logits, kernel, mask=None, den=None):
    # neighborhood.smooth_logits and smooth_logits_batch before the step (pure-steps 9b1e755)
    a = _separable_1d(kernel).to(logits)
    x4 = (lambda t: t.view(1, 1, *t.shape) if t.ndim == 2 else t.unsqueeze(1))
    if mask is None:
        return _sep_correlate(x4(logits), a, "reflect").reshape(logits.shape)
    m = mask.to(logits)
    num = _sep_correlate(x4(logits * m), a, "reflect").reshape(logits.shape)
    return num / (den if den is not None else mask_denominator(mask, kernel))


def measure(ref, out):
    """The Close rule of the step (rtol 1e-4, atol 1e-4 x RMS of the reference
    field): (max error as a fraction of the tolerance, values past it). Close
    itself also takes a p99 by torch.quantile, which refuses past 2**24 values;
    and it takes equal infinities for an error (inf - inf is NaN), here none."""
    r, o = ref.double(), out.double()
    both_nan = (torch.isnan(r) & torch.isnan(o)) | (torch.isinf(r) & (r == o))
    finite = torch.isfinite(r)
    rms = float(r[finite].square().mean().sqrt()) if finite.any() else 0.0
    tol = 1e-4 * r.abs() + 1e-4 * rms
    err = torch.where(both_nan, torch.zeros_like(r), (o - r).abs())
    ratio = torch.where(tol > 0, err / tol, torch.where(err > 0, torch.inf, 0.0))
    ratio = torch.nan_to_num(ratio, nan=torch.inf)
    if not ratio.numel():
        return 0.0, 0
    return float(ratio.max()), int((ratio > 1).sum())


#: label -> max error as a fraction of the tolerance, for the report at the end
MEASURED: dict = {}


def check(ref, out, label=""):
    assert out.shape == ref.shape and out.dtype == ref.dtype and out.device == ref.device, (
        out.shape, ref.shape, out.dtype, ref.dtype, out.device, ref.device)
    worst, failed = measure(ref, out)
    MEASURED[label] = max(worst, MEASURED.get(label, 0.0))
    assert failed == 0, (label, worst, failed)
    if ref.numel() <= 1 << 24 and not torch.isinf(ref).any():  # the step's own rule agrees
        res = compare(Out(ref), Out(out), STEP.compare)["smoothed"]
        assert res["failed"] == 0, res
    return worst


# -- the reference ------------------------------------------------------------------

SHAPES = [(137, 151), (3, 64, 50), (1, 1), (2, 2), (2, 3, 5), (1, 1, 9), (2, 7, 1), (3, 4, 3)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("shape", SHAPES, ids=[str(s) for s in SHAPES])
def test_reference_is_the_dense_definition(shape, masked, dtype):
    for size, sigma in [(5, 1.0), (9, 1.5)]:
        args = make(shape, size, sigma, dtype, valid=0.8 if masked else None)
        out = STEP.run("reference", *args).smoothed
        assert out.shape == shape and out.dtype == dtype
        check(dense(*args).to(dtype), out, f"reference vs dense {shape} k{size} {dtype} masked={masked}")


def test_reference_is_the_old_function_within_tolerance_and_the_facade_is_the_step():
    # the old function correlated with conv2d; on the CPU that is exact float32
    for shape in [(160, 170), (4, 60, 70), (3, 3)]:
        for valid in (0.9, None):
            logits, k, mask, den = make(shape, valid=valid)
            new = STEP.run("reference", logits, k, mask, den).smoothed
            check(old_smooth_logits(logits, k, mask, den), new, f"reference vs old {shape} masked={valid is not None}")
            facade = smooth_logits if logits.ndim == 2 else smooth_logits_batch
            with use_backends("reference"):
                assert torch.equal(facade(logits, k, mask=mask, den=den), new)
                if mask is not None:  # without den the facade computes it, as the old function did
                    assert torch.equal(facade(logits, k, mask=mask), new)
    assert steps.counters()["calls"]["smooth_logits/reference"]["calls"] == 9
    logits, k, mask, den = make((3, 20, 30))
    with pytest.raises(ValueError, match="2D"):
        smooth_logits(logits, k, mask, den)
    with pytest.raises(ValueError, match="3D"):
        smooth_logits_batch(logits[0], k, mask, den)


def test_reference_edges_and_shapes():
    logits, k, mask, den = make((5, 40, 50))
    ref = STEP.run("reference", logits, k, mask, den).smoothed
    for i in range(5):  # frames are independent; (H, W) is one frame
        assert torch.equal(STEP.run("reference", logits[i], k, mask, den).smoothed, ref[i])
    # every pixel masked: the numerator is 0 and den is clamped at 1e-12
    none = torch.zeros_like(mask)
    out = STEP.run("reference", logits, k, none, mask_denominator(none, k)).smoothed
    assert torch.equal(out, torch.zeros_like(out))
    # NaN under a masked pixel spreads as in the old function (NaN * 0)
    bad = logits.clone()
    bad[:, 10, 10] = float("nan")
    bad[:, 30, 30] = float("inf")
    check(old_smooth_logits(bad, k, mask, den), STEP.run("reference", bad, k, mask, den).smoothed, "NaN and inf")
    for shape in [(0, 40, 50), (2, 0, 50), (2, 40, 0), (0, 0)]:
        x, kk, m, d = make(shape)
        assert STEP.run("reference", x, kk, m, d).smoothed.shape == shape
    with pytest.raises(ValueError, match="odd"):
        STEP.run("reference", logits, k[:4, :4], mask, den)
    with pytest.raises(ValueError, match="mask"):
        STEP.run("reference", logits, k, mask[:-1], den)
    with pytest.raises(ValueError, match="den is required"):
        STEP.run("reference", logits, k, mask, None)
    with pytest.raises(ValueError, match="B, H, W"):
        STEP.run("reference", logits[None], k, mask, den)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_reference_and_triton_on_cuda_are_float32_not_tf32():
    # the reference does not go through cuDNN, which may round float32 to TF32
    args = make((16, 2167, 2070), device="cuda", valid=0.95)
    exact = STEP.run("reference", args[0].double(), *args[1:]).smoothed
    check(exact.float(), STEP.run("reference", *args).smoothed, "cuda reference vs float64")
    check(exact.float(), STEP.run("triton", *args).smoothed, "triton vs float64")


# -- the kernels against the reference ------------------------------------------------

BACKENDS = [
    pytest.param("triton", "cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", "cpu", marks=pytest.mark.skipif(not NATIVE, reason="probixi_native has no smooth_logits")),
]

#: (label, shape, size, sigma, dtype, valid fraction or None for no mask)
CASES = [
    ("empty stack", (0, 40, 50), 5, 1.0, torch.float32, 0.9),
    ("no rows", (2, 0, 50), 5, 1.0, torch.float32, 0.9),
    ("no columns", (2, 40, 0), 5, 1.0, torch.float32, 0.9),
    ("one frame (H, W)", (137, 151), 5, 1.0, torch.float32, 0.9),
    ("one pixel", (1, 1, 1), 5, 1.0, torch.float32, 1.0),
    ("one pixel (H, W)", (1, 1), 5, 1.0, torch.float32, None),
    ("2 x 2 frames", (3, 2, 2), 5, 1.0, torch.float32, 0.7),
    ("frame smaller than the kernel", (2, 3, 5), 15, 2.4, torch.float32, 0.7),
    ("one row", (1, 1, 300), 5, 1.0, torch.float32, 0.9),
    ("one column", (1, 300, 1), 5, 1.0, torch.float32, 0.9),
    ("1 x 1 kernel", (2, 33, 35), 1, 1.0, torch.float32, 0.9),
    ("odd sizes", (3, 129, 131), 5, 1.0, torch.float32, 0.9),
    ("k 15", (2, 64, 80), 15, 2.4, torch.float32, 0.9),
    ("every pixel masked", (2, 50, 60), 5, 1.0, torch.float32, 0.0),
    ("sparse mask", (2, 50, 60), 5, 1.0, torch.float32, 0.03),
    ("no mask", (2, 50, 60), 5, 1.0, torch.float32, None),
    ("no mask, odd sizes", (3, 129, 131), 5, 1.0, torch.float32, None),
    ("float64", (2, 70, 90), 5, 1.0, torch.float64, 0.9),
    ("float64, no mask", (2, 70, 90), 5, 1.0, torch.float64, None),
    ("float64, frame smaller than the kernel", (2, 2, 3), 5, 1.0, torch.float64, 0.8),
    ("PAL-size frame (H, W)", (3333, 3212), 5, 1.0, torch.float32, 0.95),
    ("bR-size stack", (16, 2167, 2070), 5, 1.0, torch.float32, 0.95),
]


@pytest.mark.parametrize("backend,device", BACKENDS)
@pytest.mark.parametrize("label,shape,size,sigma,dtype,valid", CASES, ids=[c[0] for c in CASES])
def test_kernel_matches_the_reference(backend, device, label, shape, size, sigma, dtype, valid):
    args = make(shape, size, sigma, dtype, device, valid=valid)
    check(STEP.run("reference", *args).smoothed, STEP.run(backend, *args).smoothed, f"{backend} {label}")


@pytest.mark.parametrize("backend,device", BACKENDS)
def test_kernel_takes_strided_inputs_nan_and_other_dtypes_of_den(backend, device):
    logits, k, mask, den = make((3, 80, 90), device=device)
    lt = logits.transpose(1, 2).contiguous().transpose(1, 2)  # same values, not C-contiguous
    mt = mask.t().contiguous().t()
    dt = den.t().contiguous().t()
    assert not (lt.is_contiguous() or mt.is_contiguous() or dt.is_contiguous())
    ref = STEP.run("reference", logits, k, mask, den).smoothed
    check(ref, STEP.run(backend, lt, k, mt, dt).smoothed, f"{backend} strided")
    l64 = logits.double()
    check(STEP.run("reference", l64, k, mask, den).smoothed, STEP.run(backend, l64, k, mask, den).smoothed,
          f"{backend} float64 logits, float32 kernel and den")
    bad = logits.clone()
    bad[:, 10, 10] = float("nan")
    bad[:, 40, 40] = float("inf")
    bad[:, 0, 0] = float("-inf")
    for m, d in ((mask, den), (None, None)):
        check(STEP.run("reference", bad, k, m, d).smoothed, STEP.run(backend, bad, k, m, d).smoothed,
              f"{backend} NaN and inf, masked={m is not None}")


@pytest.mark.skipif(not NATIVE, reason="probixi_native has no smooth_logits")
def test_rust_is_the_same_on_any_number_of_threads(monkeypatch):
    args = make((5, 301, 257))
    monkeypatch.setenv("PROBIXI_NATIVE_THREADS", "1")
    one = STEP.run("rust", *args).smoothed
    monkeypatch.setenv("PROBIXI_NATIVE_THREADS", "7")
    assert torch.equal(STEP.run("rust", *args).smoothed, one)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_indexes_stacks_beyond_two_to_the_31():
    # frames are independent: the last ones of a stack past 2**31 values match
    # the reference run on them alone
    free, _ = torch.cuda.mem_get_info()
    H, W = 2048, 2048
    B = 2**31 // (H * W) + 2
    if 3 * B * H * W * 4 > 0.8 * free:
        pytest.skip(f"needs {3 * B * H * W * 4 / 1e9:.0f} GB of GPU memory")
    tail, k, mask, den = make((2, H, W), device="cuda")
    x = torch.zeros((B, H, W), device="cuda")
    x[-2:] = tail
    out = STEP.run("triton", x, k, mask, den).smoothed
    del x
    check(STEP.run("reference", tail, k, mask, den).smoothed, out[-2:], "triton past 2**31")
    assert not out[:-2].any()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_on_a_pal_size_stack():
    args = make((16, 3333, 3212), device="cuda")
    check(STEP.run("reference", *args).smoothed, STEP.run("triton", *args).smoothed, "triton PAL-size stack")


# -- dispatch -----------------------------------------------------------------------


def test_accepts_refuses_only_dtype_device_and_gradients():
    from probixi.steps.smooth_logits import rust

    logits, k, mask, den = make((2, 30, 40))
    assert rust.accepts(logits, k, mask, den).mask is None
    assert rust.accepts(logits, k).mask is None
    assert rust.accepts(logits.half(), k, mask, den).mask is False
    assert rust.accepts(logits, k, mask.float(), den).mask is False
    assert rust.accepts(logits.requires_grad_(), k, mask, den).mask is False
    big = torch.zeros((64, 4000, 4000), device="meta")  # sizes never matter
    assert rust.accepts(big, k, mask, den).mask is False  # not on the CPU
    huge = torch.zeros((1, 1, 1)).expand(64, 4000, 4000)
    assert rust.accepts(huge, k, mask, den).mask is None
    tiny = torch.zeros((1, 1))
    assert rust.accepts(tiny, k, torch.ones((1, 1), dtype=torch.bool), torch.ones((1, 1))).mask is None
    if CUDA:
        from probixi.steps.smooth_logits import triton

        lc, kc, mc, dc = (t.cuda() for t in make((2, 30, 40)))
        assert triton.accepts(lc, kc, mc, dc).mask is None
        assert triton.accepts(lc, kc).mask is None
        assert triton.accepts(lc.half(), kc, mc, dc).mask is False
        assert triton.accepts(lc, kc.cpu(), mc, dc).mask is False
        huge_cuda = torch.zeros((1, 1, 1), device="cuda").expand(64, 4000, 4000)
        assert triton.accepts(huge_cuda, kc, mc, dc).mask is None


def test_the_step_runs_on_the_plan_and_falls_back_when_the_kernel_is_missing():
    logits, k, mask, den = make((2, 40, 50))
    ref = STEP.run("reference", logits, k, mask, den).smoothed
    with use_env(Env(native="probixi_native is not installed")):
        with pytest.warns(FallbackWarning, match="not installed"):
            check(ref, STEP(logits, k, mask, den).smoothed, "dispatch, no native")
    assert "smooth_logits/reference" in steps.counters()["calls"]
    if NATIVE:
        with use_env(Env(native=None)), warnings.catch_warnings():
            warnings.simplefilter("error")
            check(ref, STEP(logits, k, mask, den).smoothed, "dispatch, native")
            check(ref, smooth_logits_batch(logits, k, mask, den), "dispatch, native, facade")
        assert steps.counters()["calls"]["smooth_logits/rust"]["calls"] == 2
    if CUDA:
        args = [t.cuda() for t in (logits, k, mask, den)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check(ref.cuda(), STEP(*args).smoothed, "dispatch, cuda")
            check(ref[0].cuda(), smooth_logits(args[0][0], *args[1:]), "dispatch, cuda, facade")
        assert steps.counters()["calls"]["smooth_logits/triton"]["calls"] == 2


def test_peakfinder_scores_through_the_step():
    import sim

    from probixi.peakfinding.noise.calibrate import calibrate_noise
    from probixi.peakfinding.noise.model import NoiseModel
    from probixi.peakfinding.peaks.peakfinder import PeakFinder

    frames = sim.simulate_noise_frames((96, 96), 20, background=100.0, noise_sigma=10.0, seed=3)
    nm = NoiseModel((96, 96), mode="online")
    cal = calibrate_noise(nm, [torch.from_numpy(f) for f in frames])
    finder = PeakFinder(nm, matched_filter=True)
    cal.apply(nm, finder)
    frame = torch.from_numpy(frames[0]).to(nm.pixel.mean_)
    frame[40:43, 50:53] += 400.0  # a peak
    steps.reset_counters()
    with use_backends("reference"):
        scores = finder.score(frame)
        batch = finder.score_batch(torch.stack([frame, frame + 5.0]))
    assert steps.counters()["calls"]["smooth_logits/reference"]["calls"] == 2  # score and score_batch
    # the posterior as the old function smoothed it
    pred = finder._pred()
    mean, var = finder._effective_background(frame, pred)
    z = (frame - mean) / var.sqrt()
    raw = -math.log(finder.kappa) + 0.5 * z * z * (1.0 - 1.0 / (finder.kappa * finder.kappa))
    logits = torch.where(pred["mask"] & (frame > mean), raw, 0.0) + finder.log_prior_odds
    old = old_smooth_logits(logits, finder._kernel, pred["mask"], finder._smooth_den)
    expect = torch.where(pred["mask"], torch.sigmoid(old), 0.0)
    check(expect, scores["posterior"], "PeakFinder.score vs the old smoothing")
    check(scores["posterior"], batch["posterior"][0], "PeakFinder.score_batch frame 0")
    assert batch["posterior"].shape == (2, 96, 96)
    assert float(scores["posterior"][41, 51]) > 0.5


def test_zz_report_measured_errors():
    # one line per kind of comparison (pytest -s): the error as a fraction of the tolerance
    groups: dict = {}
    for label, worst in MEASURED.items():
        groups.setdefault(label.split(" ")[0], []).append(f"{label}={worst:.4f}")
    for name, items in sorted(groups.items()):
        print(f"\nMEASURED {name}: " + "; ".join(items))
