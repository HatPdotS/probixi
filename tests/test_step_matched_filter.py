"""The step matched_filter: the reference against the definition (a dense
float64 correlation) and against the function it replaces, the Triton and Rust
kernels against the reference on synthetic stacks with their edge cases, and
PeakFinder's torch path through the step."""

from __future__ import annotations

import math
import warnings

import pytest
import torch
import torch.nn.functional as F

from probixi import steps
from probixi._env import Env, use_env
from probixi.peakfinding.peaks.neighborhood import (
    _sep_correlate,
    _separable_1d,
    gaussian_kernel_2d,
    matched_filter_denominator,
    matched_filter_z,
)
from probixi.steps import FallbackWarning, use_backends
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.matched_filter import Out, Params

CUDA = torch.cuda.is_available()
NATIVE = has("matched_filter_f32") is None
STEP = steps.get("matched_filter")
#: PeakFinder's bank: (size, sigma)
BANK = [(7, 1.0), (11, 1.6), (15, 2.4)]


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def make(shape, size=7, sigma=1.0, dtype=torch.float32, device="cpu", valid=0.9, seed=0, spots=20):
    """z: unit noise plus bright spots; a random mask with ``valid`` of the
    pixels; the kernel and its denominator, as PeakFinder builds them."""
    gen = torch.Generator().manual_seed(seed)
    H, W = shape[-2:]
    z = torch.randn(shape, generator=gen, dtype=torch.float64)
    if z.numel() and spots:
        flat = z.view(-1)
        idx = torch.randint(0, flat.numel(), (spots,), generator=gen)
        flat[idx] += 50.0 * torch.rand(spots, generator=gen, dtype=torch.float64)
    mask = torch.rand((H, W), generator=gen) < valid
    k = gaussian_kernel_2d(size, sigma, dtype=dtype)
    den = matched_filter_denominator(mask, k) if H and W else torch.zeros((H, W), dtype=dtype)
    return z.to(dtype).to(device), k.to(device), mask.to(device), den.to(device)


def dense(z, kernel, mask, den, scale=1.0):
    """The definition, in float64 on the CPU: sum over the k x k window of
    u m z, zero-padded, over sqrt(max(den, 1e-12)), over the scale."""
    z, kernel, mask, den = (t.detach().cpu() for t in (z, kernel, mask, den))
    u = kernel.double() / kernel.double().norm()
    k = u.shape[0]
    H, W = z.shape[-2:]
    zm = (z.double() * mask.double()).reshape(-1, 1, H, W)
    num = F.conv2d(F.pad(zm, (k // 2,) * 4), u.view(1, 1, k, k)).reshape(z.shape)
    return num / den.double().clamp_min(1e-12).sqrt() / scale


def old_matched_filter_z(z, kernel, mask, den=None):
    # neighborhood.matched_filter_z before it became a step (pure-steps 9b1e755)
    u = (kernel / kernel.norm().clamp_min(1e-12)).to(z)
    kH, kW = u.shape
    uhat = _separable_1d(u)
    zb = z.view(1, 1, *z.shape) if z.ndim == 2 else z.unsqueeze(1)
    zm = zb * mask.to(z).view(1, 1, *mask.shape)
    num = _sep_correlate(zm, uhat, "constant")
    if den is None:
        pad = (kW // 2, kW // 2, kH // 2, kH // 2)
        m = mask.to(z).view(1, 1, *mask.shape)
        den = F.conv2d(F.pad(m, pad), (u * u).view(1, 1, kH, kW)).reshape(mask.shape)
    return num.reshape(z.shape) / den.clamp_min(1e-12).sqrt()


def check(ref, out, label=""):
    assert out.shape == ref.shape and out.dtype == ref.dtype and out.device == ref.device
    res = compare(Out(ref), Out(out), STEP.compare)["T"]
    print(f"matched_filter {label}: max {res.get('max_of_tol', 0.0):.4f} of tolerance, n {res['n']}")
    assert res["failed"] == 0, res
    return res


# -- the reference ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size,sigma", BANK)
@pytest.mark.parametrize("shape", [(137, 151), (3, 64, 50)])
def test_reference_is_the_dense_correlation(shape, size, sigma, dtype):
    args = make(shape, size, sigma, dtype, valid=0.8)
    for scale in (1.0, 1.37):
        T = STEP.run("reference", *args, Params(scale)).T
        assert T.shape == shape and T.dtype == dtype
        check(dense(*args, scale=scale).to(dtype), T, f"reference vs dense {shape} k{size} {dtype} s{scale}")


def test_reference_is_the_old_function_within_tolerance_and_the_facade_is_the_step():
    # the old function correlated with conv2d; on the CPU that is exact float32
    for shape in [(160, 160), (4, 160, 170)]:
        for size, sigma in BANK:
            z, k, mask, den = make(shape, size, sigma)
            new = STEP.run("reference", z, k, mask, den, Params()).T
            check(old_matched_filter_z(z, k, mask, den), new, f"reference vs old {shape} k{size}")
            with use_backends("reference"):
                assert torch.equal(matched_filter_z(z, k, mask, den=den), new)
                assert torch.equal(matched_filter_z(z, k, mask, den=den, zm=z * mask), new)
                # without den, the facade computes it as the old function did
                u = k / k.norm()
                inline = F.conv2d(F.pad(mask.float()[None, None], (size // 2,) * 4), (u * u)[None, None])[0, 0]
                assert torch.equal(matched_filter_z(z, k, mask), STEP.run("reference", z, k, mask, inline, Params()).T)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("size,sigma", BANK)
def test_reference_and_triton_on_cuda_are_float32_not_tf32(size, sigma):
    # cuDNN takes TF32 for large float32 convolutions on GH200 (14-22 times the
    # tolerance for the 15-tap filter); the reference does not convolve with it
    z, k, mask, den = make((16, 2167, 2070), size, sigma, device="cuda", valid=0.95)
    exact = STEP.run("reference", z.double(), k, mask, den.double(), Params()).T
    check(exact.float(), STEP.run("reference", z, k, mask, den, Params()).T, f"cuda reference vs float64 k{size}")
    check(exact.float(), STEP.run("triton", z, k, mask, den, Params()).T, f"triton vs float64 k{size}")


def test_reference_scale_and_stack_and_shapes():
    z, k, mask, den = make((5, 90, 70), 11, 1.6)
    T = STEP.run("reference", z, k, mask, den, Params()).T
    assert torch.equal(STEP.run("reference", z, k, mask, den, Params(2.5)).T, T / 2.5)
    for i in range(5):  # frames are independent; (H, W) is one frame
        check(T[i], STEP.run("reference", z[i], k, mask, den, Params()).T, "frame of a stack")
    with pytest.raises(ValueError, match="odd"):
        STEP.run("reference", z, gaussian_kernel_2d(7, 1.0)[:6, :6], mask, den, Params())
    with pytest.raises(ValueError, match="mask"):
        STEP.run("reference", z, k, mask[:-1], den, Params())
    with pytest.raises(ValueError, match="B, H, W"):
        STEP.run("reference", z[None], k, mask, den, Params())


# -- the kernels against the reference ------------------------------------------------

BACKENDS = [
    pytest.param("triton", "cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", "cpu", marks=pytest.mark.skipif(not NATIVE, reason="probixi_native has no matched_filter")),
]

#: (label, shape, size, sigma, dtype, valid fraction, scale)
CASES = [
    ("empty stack", (0, 40, 50), 7, 1.0, torch.float32, 0.9, 1.0),
    ("no rows", (2, 0, 50), 7, 1.0, torch.float32, 0.9, 1.0),
    ("no columns", (2, 40, 0), 7, 1.0, torch.float32, 0.9, 1.0),
    ("one frame (H, W)", (137, 151), 11, 1.6, torch.float32, 0.9, 1.0),
    ("one pixel", (1, 1, 1), 15, 2.4, torch.float32, 1.0, 1.0),
    ("frame smaller than the kernel", (2, 3, 5), 15, 2.4, torch.float32, 0.7, 1.0),
    ("one row", (1, 1, 300), 7, 1.0, torch.float32, 0.9, 1.0),
    ("one column", (1, 300, 1), 7, 1.0, torch.float32, 0.9, 1.0),
    ("1 x 1 kernel", (2, 33, 35), 1, 1.0, torch.float32, 0.9, 1.0),
    ("k 7, odd sizes", (3, 129, 131), 7, 1.0, torch.float32, 0.9, 1.0),
    ("k 11, odd sizes", (3, 129, 131), 11, 1.6, torch.float32, 0.9, 1.0),
    ("k 15, odd sizes", (3, 129, 131), 15, 2.4, torch.float32, 0.9, 1.0),
    ("wide kernel", (2, 64, 80), 31, 5.0, torch.float32, 0.9, 1.0),
    ("every pixel masked", (2, 50, 60), 11, 1.6, torch.float32, 0.0, 1.0),
    ("sparse mask", (2, 50, 60), 11, 1.6, torch.float32, 0.03, 1.0),
    ("no mask", (2, 50, 60), 11, 1.6, torch.float32, 1.0, 1.0),
    ("scale", (2, 70, 90), 15, 2.4, torch.float32, 0.9, 1.31),
    ("float64", (2, 70, 90), 11, 1.6, torch.float64, 0.9, 1.0),
    ("float64, scale", (2, 70, 90), 15, 2.4, torch.float64, 0.9, 0.83),
    ("bR-size stack", (16, 2167, 2070), 15, 2.4, torch.float32, 0.95, 1.0),
]


@pytest.mark.parametrize("backend,device", BACKENDS)
@pytest.mark.parametrize("label,shape,size,sigma,dtype,valid,scale", CASES, ids=[c[0] for c in CASES])
def test_kernel_matches_the_reference(backend, device, label, shape, size, sigma, dtype, valid, scale):
    args = (*make(shape, size, sigma, dtype, device, valid=valid), Params(scale))
    check(STEP.run("reference", *args).T, STEP.run(backend, *args).T, f"{backend} {label}")


@pytest.mark.parametrize("backend,device", BACKENDS)
def test_kernel_takes_strided_inputs_and_other_dtypes_of_den(backend, device):
    z, k, mask, den = make((3, 80, 90), 11, 1.6, device=device)
    zt = z.transpose(1, 2).contiguous().transpose(1, 2)  # same values, not C-contiguous
    assert not zt.is_contiguous()
    check(STEP.run("reference", z, k, mask, den, Params()).T, STEP.run(backend, zt, k, mask, den, Params()).T, f"{backend} strided")
    z64 = z.double()
    check(STEP.run("reference", z64, k, mask, den, Params()).T, STEP.run(backend, z64, k, mask, den, Params()).T,
          f"{backend} float64 z, float32 kernel and den")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_indexes_stacks_beyond_two_to_the_31():
    # frames are independent: the last ones of a stack past 2**31 values match
    # the reference run on them alone
    free, _ = torch.cuda.mem_get_info()
    H, W = 2048, 2048
    B = 2**31 // (H * W) + 2
    if 3 * B * H * W * 4 > 0.8 * free:
        pytest.skip(f"needs {3 * B * H * W * 4 / 1e9:.0f} GB of GPU memory")
    tail, k, mask, den = make((2, H, W), 15, 2.4, device="cuda")
    z = torch.zeros((B, H, W), device="cuda")
    z[-2:] = tail
    T = STEP.run("triton", z, k, mask, den, Params(1.2)).T
    del z
    check(STEP.run("reference", tail, k, mask, den, Params(1.2)).T, T[-2:], "triton past 2**31")
    assert not T[:-2].any()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_on_a_pal_size_stack():
    args = (*make((16, 3333, 3212), 15, 2.4, device="cuda"), Params(1.1))
    check(STEP.run("reference", *args).T, STEP.run("triton", *args).T, "triton PAL-size stack")


# -- dispatch -----------------------------------------------------------------------


def test_accepts_refuses_only_dtype_device_and_gradients():
    from probixi.steps.matched_filter import rust

    z, k, mask, den = make((2, 30, 40), 7, 1.0)
    assert rust.accepts(z, k, mask, den, Params()).mask is None
    assert rust.accepts(z.half(), k, mask, den, Params()).mask is False
    assert rust.accepts(z, k, mask.float(), den, Params()).mask is False
    assert rust.accepts(z.requires_grad_(), k, mask, den, Params()).mask is False
    big = torch.zeros((64, 4000, 4000), device="meta")  # sizes never matter
    assert rust.accepts(big, k, mask, den, Params()).mask is None
    if CUDA:
        from probixi.steps.matched_filter import triton

        zc, kc, mc, dc = (t.cuda() for t in make((2, 30, 40), 7, 1.0))
        assert triton.accepts(zc, kc, mc, dc, Params()).mask is None
        assert triton.accepts(zc.half(), kc, mc, dc, Params()).mask is False
        assert triton.accepts(zc, kc.cpu(), mc, dc, Params()).mask is False
        assert triton.accepts(big.to("meta"), kc, mc, dc, Params()).mask is False  # not CUDA


def test_the_step_runs_on_the_plan_and_falls_back_when_the_kernel_is_missing():
    z, k, mask, den = make((2, 40, 50), 11, 1.6)
    ref = STEP.run("reference", z, k, mask, den, Params()).T
    with use_env(Env(native="probixi_native is not installed")):
        with pytest.warns(FallbackWarning, match="not installed"):
            check(ref, STEP(z, k, mask, den, Params()).T, "dispatch, no native")
    assert "matched_filter/reference" in steps.counters()["calls"]
    if NATIVE:
        with use_env(Env(native=None)), warnings.catch_warnings():
            warnings.simplefilter("error")
            check(ref, STEP(z, k, mask, den, Params()).T, "dispatch, native")
        assert "matched_filter/rust" in steps.counters()["calls"]
    if CUDA:
        args = [t.cuda() for t in (z, k, mask, den)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check(ref.cuda(), STEP(*args, Params()).T, "dispatch, cuda")
        assert "matched_filter/triton" in steps.counters()["calls"]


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
    steps.reset_counters()
    with use_backends("reference"):
        scores = finder.score(frame)
        batch = finder.score_batch(torch.stack([frame, frame + 5.0]))
    calls = steps.counters()["calls"]["matched_filter/reference"]
    assert calls["calls"] == 3 * 2  # three kernels, for score and for score_batch
    pred = finder._pred()
    mean, var = finder._effective_background(frame, pred)
    z = (frame - mean) / var.sqrt()
    expect = None
    for kern in finder._mf_kernels:
        t = old_matched_filter_z(z, kern, pred["mask"], matched_filter_denominator(pred["mask"], kern))
        expect = t if expect is None else torch.maximum(expect, t)
    check(expect, scores["mf_max"], "PeakFinder.score vs the old matched filter")
    assert batch["mf_max"].shape == (2, 96, 96)
    assert math.isfinite(float(batch["mf_max"].abs().max()))


def test_close_reports_the_p99_of_a_stack_past_torch_quantiles_limit():
    # torch.quantile refuses more than 2**24 values: a stack of frames has more
    import numpy as np

    from probixi.steps._capture import _quantile

    gen = torch.Generator().manual_seed(4)
    small = torch.rand(1000, generator=gen, dtype=torch.float64)
    assert _quantile(small, 0.99) == float(small.quantile(0.99))
    big = torch.rand(2**24 + 7, generator=gen, dtype=torch.float64)
    assert _quantile(big, 0.99) == pytest.approx(float(np.quantile(big.numpy(), 0.99)), rel=1e-12)
    ref = torch.randn((2, 2**12, 2**11 + 1), generator=gen)
    res = compare(Out(ref), Out(ref * (1 + 1e-6)), STEP.compare)["T"]
    assert res["failed"] == 0 and 0 < res["p99_of_tol"] <= res["max_of_tol"] < 0.02
