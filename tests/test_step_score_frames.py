"""score_frames: the reference against the code it replaces (PeakFinder's
per-frame scoring and its stacked matched filter), and the Triton (CUDA)
backend against the reference on synthetic stacks with their edge cases.

Inputs as the batched pipeline makes them: frames over a radial background
with Poisson-like noise and bright spots, the frame models' mean and variance
(unscaled), a random valid mask with a dead row, the 5 x 5 smoothing kernel and
the bank (7, 11, 15) with their denominators from the step mask_constants.

Tolerances are the step's (docs/design/step-backends.md §9): every field
Close (rtol 1e-4, atol 1e-4 x the field's RMS).
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch

from probixi import steps
from probixi.peakfinding.peaks.neighborhood import gaussian_kernel_2d, smooth_logits
from probixi.steps import FallbackWarning, use_backends
from probixi.steps._capture import Close
from probixi.steps._native import has
from probixi.steps.mask_constants import STEP as MASK_CONSTANTS
from probixi.steps.mask_constants import Params as MaskParams
from probixi.steps.mask_constants import dtype_name
from probixi.steps.matched_filter import STEP as MATCHED_FILTER
from probixi.steps.matched_filter import Params as MatchedFilterParams
from probixi.steps.score_frames import Out, Params

CUDA = torch.cuda.is_available()
NATIVE = has("matched_filter_f32") is None
STEP = steps.get("score_frames")
#: PeakFinder's bank: (size, sigma)
BANK = [(7, 1.0), (11, 1.6), (15, 2.4)]
FIELDS = Out._fields


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def make(B=3, H=40, W=52, *, bank=3, dtype=torch.float32, device="cpu", valid=0.9, seed=0, spots=10,
         var_scale=1.13, kappa=7.5, prior=2e-3, scales=(1.07, 1.12, 1.2)):
    """Keyword arguments of one call."""
    g = torch.Generator().manual_seed(seed)
    f64 = torch.float64
    yy, xx = torch.meshgrid(torch.arange(H, dtype=f64), torch.arange(W, dtype=f64), indexing="ij")
    r = ((yy - 0.4 * H) ** 2 + (xx - 0.55 * W) ** 2).sqrt()
    level = 0.7 + 0.6 * torch.rand((B, 1, 1), generator=g, dtype=f64)
    mean = (30.0 * torch.exp(-r / 20.0) + 3.0) * level
    var = 1.5 * mean.clamp_min(0) + 0.8
    frames = mean + var.sqrt() * torch.randn((B, H, W), generator=g, dtype=f64)
    if H > 2 and W > 2:
        for b in range(B):
            for _ in range(spots):
                y0 = int(torch.randint(1, H - 1, (1,), generator=g))
                x0 = int(torch.randint(1, W - 1, (1,), generator=g))
                frames[b, y0 - 1:y0 + 2, x0 - 1:x0 + 2] += 40.0 + 200.0 * torch.rand((3, 3), generator=g, dtype=f64)
    if B * H * W:
        var.view(-1)[0] = 0.0  # a pixel at the variance floor
    mask = torch.rand((H, W), generator=g) < valid
    if H > 4:
        mask[H // 2] = False  # a dead row
    kernel = gaussian_kernel_2d(5, 1.0, dtype=dtype)
    kernels = tuple(gaussian_kernel_2d(k, s, dtype=dtype) for k, s in BANK[:bank])
    c = MASK_CONSTANTS.run("reference", mask, kernel, kernels, MaskParams(None, dtype_name(dtype)))
    kw = dict(
        frames=frames.to(dtype), mean=mean.to(dtype), var=var.to(dtype), mask=mask, kernel=kernel,
        den=c.smooth_den, bank=kernels, bank_den=c.mf_den,
        params=Params(var_scale ** 2, kappa, math.log(prior / (1 - prior)), tuple(scales[:bank])),
    )
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else tuple(t.to(device) for t in v) if k == "bank" else v)
            for k, v in kw.items()}


def former(frames, mean, var, mask, kernel, den, bank, bank_den, params):
    """The code score_frames replaces: PeakFinder.prepare's matched filter on
    the stack (its variances scaled by batch._prepared), then PeakFinder.score's
    per-frame branch, one frame at a time, its mean and variance from the noise
    model's prediction (pixel-only blend, calibrated scale)."""
    scale = params.var_scale2
    variances = var * scale
    z = (frames - mean) / variances.clamp_min(1e-12).sqrt()
    z = torch.where(mask, z, torch.zeros_like(z))
    T = None
    for k, d, s in zip(bank, bank_den.unbind(0), params.mf_scales):
        t = MATCHED_FILTER(z, k, mask, d, MatchedFilterParams(s)).T
        T = t if T is None else torch.maximum(T, t)
    kappa = params.kappa
    out = {k: [] for k in FIELDS}
    for b in range(frames.shape[0]):
        frame = frames[b]
        pmean, pvar = mean[b] * 1.0, var[b] * scale  # predict: pixel weight 1, var_scale ** 2
        m, v = pmean, pvar.clamp_min(1e-12)
        excess = frame - m
        zb = excess / v.sqrt()
        log_bf_raw = -math.log(kappa) + 0.5 * zb * zb * (1.0 - 1.0 / (kappa * kappa))
        log_bf = torch.where(mask & (frame > m), log_bf_raw, 0.0)
        logits = log_bf + params.log_prior_odds
        sm = smooth_logits(logits, kernel, mask=mask, den=den)
        posterior = torch.where(mask, torch.sigmoid(sm), 0.0)
        for k, x in zip(FIELDS, (excess, zb, log_bf, posterior, v, T[b] if T is not None else None)):
            out[k].append(x)
    return Out(*(torch.stack(out[k]) if out[k][0] is not None else frames.new_empty((0,)) for k in FIELDS))


def check(ref, out, label=""):
    for k in FIELDS:
        r, o = getattr(ref, k), getattr(out, k)
        assert o.dtype == r.dtype, (label, k, o.dtype, r.dtype)
        res = Close()(r, o)
        assert res["failed"] == 0, (label, k, res)


@pytest.mark.parametrize("bank", [3, 1, 0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_is_the_former_code(bank, dtype):
    kw = make(bank=bank, dtype=dtype)
    with use_backends("reference"):
        ref = STEP.run("reference", **kw)
        old = former(**kw)
    for k in FIELDS:
        assert torch.equal(getattr(ref, k), getattr(old, k)), k
    assert ref.mf_max.shape == ((3, 40, 52) if bank else (0,))


def test_reference_runs_the_members_through_dispatch():
    kw = make(B=2)
    mark = steps.counters()
    STEP.run("reference", **kw)
    calls = steps.since(mark)["calls"]
    assert calls["matched_filter/reference" if not NATIVE else "matched_filter/rust"]["calls"] == 3, calls
    assert any(k.startswith("smooth_logits/") for k in calls), calls


def test_reference_edges():
    for B, H, W in [(0, 10, 12), (1, 1, 1), (2, 1, 9), (2, 9, 1), (1, 3, 4)]:
        kw = make(B=B, H=H, W=W, spots=0)
        out = STEP.run("reference", **kw)
        for k in FIELDS[:5]:
            assert getattr(out, k).shape == (B, H, W), (B, H, W, k)


CASES = [
    # label, B, H, W, bank, dtype, valid
    ("stack", 4, 40, 52, 3, torch.float32, 0.9),
    ("one frame", 1, 64, 300, 3, torch.float32, 0.9),
    ("tile edges", 3, 9, 129, 3, torch.float32, 0.8),
    ("narrower than the bank", 2, 6, 5, 3, torch.float32, 0.9),
    ("one row", 2, 1, 40, 3, torch.float32, 0.9),
    ("one column", 2, 40, 1, 3, torch.float32, 0.9),
    ("one pixel", 2, 1, 1, 3, torch.float32, 1.0),
    ("one kernel", 3, 40, 52, 1, torch.float32, 0.9),
    ("two kernels", 3, 40, 52, 2, torch.float32, 0.9),
    ("no bank", 3, 40, 52, 0, torch.float32, 0.9),
    ("all masked", 2, 20, 30, 3, torch.float32, 0.0),
    ("float64", 3, 40, 52, 3, torch.float64, 0.9),
    ("many frames", 17, 33, 70, 3, torch.float32, 0.9),
]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("label,B,H,W,bank,dtype,valid", CASES, ids=[c[0] for c in CASES])
def test_triton_matches_the_reference(label, B, H, W, bank, dtype, valid):
    kw = make(B=B, H=H, W=W, bank=bank, dtype=dtype, device="cuda", valid=valid)
    with use_backends("reference"):
        ref = STEP.run("reference", **kw)
    out = STEP.run("triton", **kw)
    check(ref, out, label)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_matches_the_unfused_kernels():
    # the members' own kernels (the production path before the fusion) form the
    # same values with the same operations: Close, and in practice equal
    kw = make(B=5, H=96, W=257, device="cuda")
    unfused = STEP.run("reference", **kw)
    out = STEP.run("triton", **kw)
    check(unfused, out, "unfused")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_takes_strided_inputs_and_nan():
    kw = make(B=3, H=40, W=52, device="cuda")
    big = torch.zeros((3, 40, 104), device="cuda")
    big[:, :, ::2] = kw["frames"]
    kw2 = dict(kw, frames=big[:, :, ::2])
    kw2["var"] = kw["var"].clone()
    kw2["var"][1, 5, 7] = float("nan")
    with use_backends("reference"):
        ref = STEP.run("reference", **kw2)
    out = STEP.run("triton", **kw2)
    check(ref, out, "strided, nan")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_dispatch_runs_triton_on_cuda_and_falls_back_beyond_the_bank():
    kw = make(B=2, device="cuda")
    mark = steps.counters()
    STEP(**kw)
    assert steps.since(mark)["calls"]["score_frames/triton"]["calls"] == 1, steps.since(mark)
    four = tuple(gaussian_kernel_2d(k, s, device="cuda") for k, s in BANK + [(19, 3.0)])
    c = MASK_CONSTANTS.run("reference", kw["mask"], kw["kernel"], four, MaskParams(None, "float32"))
    kw4 = dict(kw, bank=four, bank_den=c.mf_den, params=kw["params"]._replace(mf_scales=(1.0,) * 4))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        STEP(**kw4)
    assert any(issubclass(x.category, FallbackWarning) for x in w)
