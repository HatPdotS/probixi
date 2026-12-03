"""The step mask_constants: the reference against the functions it replaces, and
the Triton (CUDA) and Rust (CPU) kernels against the reference.

Kernels are compared with the step's rules (``Close``: rtol 1e-4, atol 1e-4 x
the field's RMS); a bool mask's count is an integer and must agree exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from probixi import steps
from probixi._env import Env, use_env
from probixi.peakfinding.peaks.neighborhood import gaussian_kernel_2d
from probixi.steps import FallbackError, use_backends
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.mask_constants import Out, Params, dtype_name

CUDA = torch.cuda.is_available()
NATIVE = has("mask_correlate_f32") is None
STEP = steps.get("mask_constants")
DTYPES = [torch.float32, torch.float64]
NAMES = {torch.float32: "float32", torch.float64: "float64"}


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def smooth_kernel(dtype=torch.float32, device="cpu"):
    return gaussian_kernel_2d(5, 1.0, device=device, dtype=dtype)


def bank(dtype=torch.float32, device="cpu", scales=(1.0, 1.6, 2.4)):
    # PeakFinder's matched-filter bank: k = 2 ceil(3 sigma) + 1 (7, 11, 15)
    return tuple(gaussian_kernel_2d(2 * math.ceil(3.0 * s) + 1, s, device=device, dtype=dtype) for s in scales)


def random_mask(shape, p_valid=0.8, seed=0, device="cpu", weights=False):
    gen = torch.Generator().manual_seed(seed)
    valid = torch.rand(shape, generator=gen) < p_valid
    # a masked block and a masked line, as detector gaps
    if shape[0] > 40 and shape[1] > 40:
        valid[10:25, 12:30] = False
        valid[:, shape[1] // 2] = False
    if weights:
        return (valid * torch.rand(shape, generator=gen)).to(device)
    return valid.to(device)


def legacy(mask, smooth, mf_kernels, annulus, dtype):
    """The functions mask_constants replaced (neighborhood.py before the step):
    cuDNN-free here, as they run on the CPU."""
    m = mask.to(dtype)
    H, W = m.shape

    def box(x, r):
        if r < 1:
            return x.clone()
        k = 2 * r + 1
        t = F.conv2d(F.pad(x.view(1, 1, H, W), (0, 0, r, r)), torch.ones(1, 1, k, 1, dtype=dtype))
        t = F.conv2d(F.pad(t, (r, r, 0, 0)), torch.ones(1, 1, 1, k, dtype=dtype))
        return t.reshape(H, W)

    count = None
    if annulus is not None:
        inner, outer = annulus
        co = box(m, outer)
        ci = box(m, inner) if inner >= 1 else torch.zeros_like(co)
        count = (co - ci).clamp_min(1.0)
    den = None
    if smooth is not None:
        k = smooth.to(dtype)
        kh, kw = k.shape
        pad = (kw // 2, kw // 2, kh // 2, kh // 2)
        den = F.conv2d(F.pad(m.view(1, 1, H, W), pad, mode="reflect"), k.view(1, 1, kh, kw))
        den = den.reshape(H, W).clamp_min(1e-12)
    mf = []
    for kernel in mf_kernels:
        u = kernel.to(dtype) / kernel.to(dtype).norm().clamp_min(1e-12)
        kh, kw = u.shape
        pad = (kw // 2, kw // 2, kh // 2, kh // 2)
        mf.append(F.conv2d(F.pad(m.view(1, 1, H, W), pad), (u * u).view(1, 1, kh, kw)).reshape(H, W))
    return Out(count, den, torch.stack(mf) if mf else m.new_empty((0, H, W)))


def agree(ref, out, label=""):
    """Assert every field agrees within the step's tolerances (each bank
    kernel's den on its own, so a field stays within torch.quantile's 2**24
    values); the worst error as a fraction of the tolerance, per field."""
    worst = {}
    for field in Out._fields:
        r, o = getattr(ref, field), getattr(out, field)
        assert (r is None) == (o is None), (label, field)
        if r is None:
            continue
        for i, (ri, oi) in enumerate(zip(r, o) if field == "mf_den" else [(r, o)]):
            res = compare(ri, oi, {"out": STEP.compare[field]})["out"]
            assert res["failed"] == 0, (label, field, i, res)
            worst[field] = max(worst.get(field, 0.0), res.get("max_of_tol", 0.0))
    return worst


def same_fields(ref, out):
    for a, b in zip(ref, out):
        assert (a is None) == (b is None)
        if a is not None:
            assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device, (a.shape, b.shape)


# -- the reference ----------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weights", [False, True])
@pytest.mark.parametrize("annulus", [(4, 9), (0, 3), (2, 1), (3, 0), (1, 1)])
def test_reference_matches_the_old_functions(dtype, weights, annulus):
    mask = random_mask((137, 151), seed=1, weights=weights)
    gen = torch.Generator().manual_seed(2)
    rect = torch.rand((3, 7), generator=gen, dtype=dtype)  # a rectangular smoothing kernel
    kernels = (*bank(dtype), torch.rand((5, 9), generator=gen, dtype=dtype))
    for smooth in (smooth_kernel(dtype), rect):
        params = Params(annulus, NAMES[dtype])
        out = STEP.run("reference", mask, smooth, kernels, params)
        ref = legacy(mask, smooth, kernels, annulus, dtype)
        same_fields(ref, out)
        agree(ref, out)
        if not weights:
            assert torch.equal(out.count, ref.count)


def test_reference_on_empty_tiny_and_uniform_masks():
    k5, kernels = smooth_kernel(), bank()
    for shape in [(0, 0), (0, 7), (7, 0)]:
        out = STEP.run("reference", torch.zeros(shape, dtype=torch.bool), k5, kernels, Params())
        assert out.count.shape == shape and out.smooth_den.shape == shape and out.mf_den.shape == (3, *shape)
    # every part optional
    out = STEP.run("reference", random_mask((20, 30)), None, (), Params(None))
    assert out.count is None and out.smooth_den is None and out.mf_den.shape == (0, 20, 30)

    # smaller than the kernel: torch's F.pad refused; the mask reflects again (numpy's "reflect")
    for shape in [(1, 1), (1, 9), (9, 1), (2, 3), (3, 2), (4, 4)]:
        mask = random_mask(shape, seed=sum(shape))
        mask.view(-1)[0] = True
        out = STEP.run("reference", mask, k5, kernels, Params((1, 2)))
        mp = np.pad(mask.numpy().astype(np.float64), 2, mode="reflect")
        k = k5.double().numpy()
        want = np.array([[(mp[i : i + 5, j : j + 5] * k).sum() for j in range(shape[1])] for i in range(shape[0])])
        np.testing.assert_allclose(out.smooth_den.double().numpy(), np.maximum(want, 1e-12), rtol=1e-6)
        assert out.count.shape == shape and out.mf_den.shape == (3, *shape)
        assert torch.isfinite(out.mf_den).all() and (out.count >= 1).all()

    H, W = 40, 50
    nothing = STEP.run("reference", torch.zeros((H, W), dtype=torch.bool), k5, kernels, Params((4, 9)))
    assert (nothing.count == 1).all() and (nothing.smooth_den == 1e-12).all() and (nothing.mf_den == 0).all()
    every = STEP.run("reference", torch.ones((H, W), dtype=torch.bool), k5, kernels, Params((4, 9)))
    assert (every.count[9:-9, 9:-9] == 19 * 19 - 9 * 9).all()
    assert (every.count[0, 0] == 10 * 10 - 5 * 5).item()  # the corner: zero outside the frame
    torch.testing.assert_close(every.smooth_den, torch.full((H, W), float(k5.sum())))  # reflected: the full kernel
    torch.testing.assert_close(every.mf_den[:, 7:-7, 7:-7], torch.ones(3, H - 14, W - 14))


def test_reference_refuses_malformed_arguments():
    mask, k5 = random_mask((20, 20)), smooth_kernel()
    with pytest.raises(ValueError, match="odd"):
        STEP.run("reference", mask, torch.ones(4, 4), (), Params())
    with pytest.raises(ValueError, match="odd"):
        STEP.run("reference", mask, None, (torch.ones(3, 2),), Params())
    with pytest.raises(ValueError, match=r"\(H, W\)"):
        STEP.run("reference", mask[None], k5, (), Params())
    with pytest.raises(ValueError, match="2D"):
        STEP.run("reference", mask, k5[None], (), Params())
    with pytest.raises(ValueError, match="dtype"):
        STEP.run("reference", mask, k5, (), Params(dtype="int32"))


def test_old_functions_route_through_the_step():
    from probixi.peakfinding.peaks.neighborhood import annulus_count, mask_denominator, matched_filter_denominator

    mask = random_mask((90, 70), seed=4)
    k5, kernels = smooth_kernel(torch.float64), bank(torch.float64)
    ref = legacy(mask, k5, kernels, (4, 9), torch.float64)
    with use_backends("reference"):
        count = annulus_count(mask, 4, 9, dtype=torch.float64)
        den = mask_denominator(mask.double(), k5)  # a float mask, as smooth_logits passes
        mf = [matched_filter_denominator(mask, k) for k in kernels]
    assert count.dtype == den.dtype == mf[0].dtype == torch.float64
    agree(ref, Out(count, den, torch.stack(mf)))
    assert steps.counters()["calls"]["mask_constants/reference"]["calls"] == 5
    with pytest.raises(ValueError, match="2D"):
        mask_denominator(mask, k5[None])


def test_peak_finder_takes_its_constants_from_the_step():
    import sim

    from probixi.peakfinding.noise.calibrate import calibrate_noise
    from probixi.peakfinding.noise.model import NoiseModel
    from probixi.peakfinding.peaks.peakfinder import PeakFinder

    shape = (96, 112)
    frames = sim.simulate_noise_frames(shape, 12, background=100.0, noise_sigma=10.0, seed=5)
    nm = NoiseModel(shape, mode="online")
    calibrate_noise(nm, [torch.from_numpy(f) for f in frames])
    nm.valid_mask[20:30, 40:60] = False
    nm._mask_version += 1
    finder = PeakFinder(nm, matched_filter=True)
    mask = finder._pred()["mask"]
    dtype = finder._kernel.dtype
    ref = legacy(mask, finder._kernel, finder._mf_kernels, (4, 9), dtype)
    agree(ref, Out(finder._annulus_count, finder._smooth_den, torch.stack(finder._mf_bank_den)))
    assert isinstance(finder._mf_bank_den, list) and len(finder._mf_bank_den) == 3
    calls = steps.counters()["calls"]
    assert sum(v["calls"] for k, v in calls.items() if k.startswith("mask_constants/")) == 1
    finder._pred()  # the mask has not changed: nothing recomputed
    calls = steps.counters()["calls"]
    assert sum(v["calls"] for k, v in calls.items() if k.startswith("mask_constants/")) == 1


# -- the kernels ---------------------------------------------------------------------------

#: (shape, annulus, bank scales): ordinary, odd and large shapes, wide radii and kernels
CASES = [
    ((137, 151), (4, 9), (1.0, 1.6, 2.4)),
    ((1, 1), (4, 9), (1.0,)),
    ((1, 300), (4, 9), (1.0, 2.4)),
    ((300, 1), (0, 3), (1.6,)),
    ((2, 3), (2, 1), (1.0,)),
    ((65, 129), (3, 0), (5.0,)),  # a 31 x 31 kernel
    ((513, 77), (20, 31), (1.0, 1.6, 2.4)),  # radii beyond the tile
]


def _kernel_case(backend, device, shape, annulus, scales, dtype, weights, seed=0):
    mask = random_mask(shape, seed=seed, device=device, weights=weights)
    k5 = smooth_kernel(dtype, device)
    kernels = bank(dtype, device, scales)
    params = Params(annulus, NAMES[dtype])
    ref = STEP.run("reference", mask, k5, kernels, params)
    out = STEP.run(backend, mask, k5, kernels, params)
    same_fields(ref, out)
    worst = agree(ref, out, (backend, shape, annulus, scales, dtype, weights))
    if not weights:
        assert torch.equal(out.count, ref.count), (backend, shape)
    return worst


def _kernel_edges(backend, device):
    k5, kernels = smooth_kernel(device=device), bank(device=device)
    for shape in [(0, 0), (0, 9), (9, 0)]:
        out = STEP.run(backend, torch.zeros(shape, dtype=torch.bool, device=device), k5, kernels, Params())
        same_fields(STEP.run("reference", torch.zeros(shape, dtype=torch.bool, device=device), k5, kernels, Params()), out)
    for fill in (False, True):
        mask = torch.full((40, 50), fill, dtype=torch.bool, device=device)
        agree(STEP.run("reference", mask, k5, kernels, Params()), STEP.run(backend, mask, k5, kernels, Params()))
    out = STEP.run(backend, random_mask((20, 30), device=device), None, (), Params(None))
    assert out.count is None and out.smooth_den is None and out.mf_den.shape == (0, 20, 30)
    # a non-contiguous mask and a uint8 mask
    mask = random_mask((60, 80), seed=7, device=device)
    for m in (mask.t(), mask.to(torch.uint8)):
        agree(STEP.run("reference", m, k5, kernels, Params()), STEP.run(backend, m, k5, kernels, Params()))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weights", [False, True])
def test_triton_matches_the_reference(dtype, weights):
    worst = {}
    for i, (shape, annulus, scales) in enumerate(CASES):
        for f, v in _kernel_case("triton", "cuda", shape, annulus, scales, dtype, weights, seed=i).items():
            worst[f] = max(worst.get(f, 0.0), v)
    print(f"triton {dtype} weights={weights}: max error / tolerance {worst}")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_on_detector_sized_masks():
    # PAL's 3333 x 3212 and a 4100 x 4090 mask: about 21 000 and 33 000 tiles
    for shape, dtype in [((3333, 3212), torch.float32), ((4100, 4090), torch.float64)]:
        worst = _kernel_case("triton", "cuda", shape, (4, 9), (1.0, 1.6, 2.4), dtype, False, seed=11)
        print(f"triton {shape} {dtype}: max error / tolerance {worst}")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_edges_and_dispatch():
    _kernel_edges("triton", "cuda")
    mask = random_mask((64, 64), device="cuda")
    with use_backends(fallback="error"):
        out = STEP(mask, smooth_kernel(device="cuda"), bank(device="cuda"), Params())
    assert out.mf_den.is_cuda and "mask_constants/triton" in steps.counters()["calls"]
    # float16 is the reference's only: a counted fallback, an error under "error"
    with use_backends(fallback="error"), pytest.raises(FallbackError, match="float16"):
        STEP(mask, smooth_kernel(device="cuda"), (), Params(dtype="float16"))


@pytest.mark.skipif(not NATIVE, reason="probixi_native has no mask_constants kernels")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weights", [False, True])
def test_rust_matches_the_reference(dtype, weights):
    worst = {}
    for i, (shape, annulus, scales) in enumerate(CASES):
        for f, v in _kernel_case("rust", "cpu", shape, annulus, scales, dtype, weights, seed=i).items():
            worst[f] = max(worst.get(f, 0.0), v)
    print(f"rust {dtype} weights={weights}: max error / tolerance {worst}")


@pytest.mark.skipif(not NATIVE, reason="probixi_native has no mask_constants kernels")
def test_rust_on_a_large_mask():
    worst = _kernel_case("rust", "cpu", (1201, 1333), (4, 9), (1.0, 1.6, 2.4), torch.float32, False, seed=12)
    print(f"rust (1201, 1333): max error / tolerance {worst}")


@pytest.mark.skipif(not NATIVE, reason="probixi_native has no mask_constants kernels")
def test_rust_edges_and_dispatch(monkeypatch):
    _kernel_edges("rust", "cpu")
    mask = random_mask((64, 64))
    for n in ("1", "3"):
        monkeypatch.setenv("PROBIXI_NATIVE_THREADS", n)
        agree(STEP.run("reference", mask, smooth_kernel(), bank(), Params()),
              STEP.run("rust", mask, smooth_kernel(), bank(), Params()))
    with use_env(Env(native=None)), use_backends(fallback="error"):
        STEP(mask, smooth_kernel(), bank(), Params())
    assert "mask_constants/rust" in steps.counters()["calls"]


def test_params_dtype_names():
    assert dtype_name(torch.float32) == "float32" and dtype_name(torch.float64) == "float64"
