"""filter_blobs: the torch reference against the old ``filter_blobs`` and
``footprint_cap`` of peakfinding/peaks/blobs.py, and the Triton (CUDA) and
Rust (CPU) kernels against the reference, on synthetic blob statistics: no
blob, one blob, millions of blobs with sizes up to ten million pixels, NaN,
inf and negative statistics, sizes at the cap, int32 sizes, strided inputs,
float32 and float64, with and without the footprint cap.

``keep`` must match exactly except at a near-tie of the size with the cap
(within 1e-4 relative, step-backends.md §9); ``cap`` must be Close (rtol 1e-4,
atol 1e-4 x RMS), with infinities and NaN in the same places. Measured errors
are printed as fractions of the tolerance (run with ``-s``)."""

from __future__ import annotations

import math

import pytest
import torch

from probixi import steps
from probixi._env import Env, use_env
from probixi.peakfinding.peaks import blobs
from probixi.steps import FallbackWarning, use_backends
from probixi.steps._capture import Close
from probixi.steps._native import has
from probixi.steps.filter_blobs import STEP, Out, Params, constants
from probixi.steps.filter_blobs import replay as adapters

CUDA = torch.cuda.is_available()
RUST = has("filter_blobs_f32") is None
KERNELS = [
    pytest.param("triton", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", marks=pytest.mark.skipif(not RUST, reason=str(has("filter_blobs_f32")))),
]
DEVICE = {"triton": "cuda", "rust": "cpu", "reference": "cpu"}

#: parameter sets: the finder's defaults, the matched-filter footprint as the
#: pipeline runs it, other cuts, a threshold that turns the footprint off, a
#: cap below every size, and limits that overflow float32
PARAMS = {
    "default": Params(),
    "footprint": Params(footprint_scale=2.4, threshold=5.0),
    "cuts": Params(size_min=1, size_max=10, eccentricity_max=3.5, peakedness_min=0.7,
                   footprint_scale=1.6, threshold=0.3, footprint_tolerance=1.5),
    "threshold_off": Params(footprint_scale=2.4, threshold=0.0),
    "negative_max": Params(size_min=1, size_max=-5, footprint_scale=2.0, threshold=2.0),
    "extreme": Params(size_min=3, size_max=2**40, eccentricity_max=1e300, peakedness_min=-1e300,
                      footprint_scale=1e-3, threshold=1e-50),
}


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


# -- inputs ----------------------------------------------------------------------------


def _blobs(n, *, seed=0, dtype=torch.float32, size_dtype=torch.int64, special=0.05, response=True,
           params=Params(footprint_scale=2.4, threshold=5.0)):
    """Blob statistics as compute_blob_stats gives them: sizes mostly 1-60
    pixels with a tail to 10^7, eccentricity >= 1 (inf for lines), peakedness
    around 1-3, matched-filter responses from a tenth to a thousand times the
    threshold. A fraction ``special`` is NaN, inf, zero or negative, and a
    tenth of the sizes sit at the floor or ceiling of the blob's own cap."""
    g = torch.Generator().manual_seed(seed)
    size = torch.randint(1, 60, (n,), generator=g)
    tail = torch.rand(n, generator=g) < 0.02
    size[tail] = torch.randint(60, 10**7, (int(tail.sum()),), generator=g)
    ecc = 1.0 + torch.empty(n, dtype=torch.float64).exponential_(0.5, generator=g)
    peak = torch.rand(n, generator=g, dtype=torch.float64) * 3.0
    thr = params.threshold if params.threshold else 5.0
    resp = thr * torch.exp(torch.empty(n, dtype=torch.float64).uniform_(math.log(0.1), math.log(1000.0), generator=g))
    if special:
        for x, values in ((ecc, (math.nan, math.inf, params.eccentricity_max)),
                          (peak, (math.nan, -math.inf, 0.0, params.peakedness_min)),
                          (resp, (math.nan, math.inf, -math.inf, 0.0, -3.0, thr))):
            for v in values:
                x[torch.rand(n, generator=g) < special / len(values)] = v
    ecc, peak, resp = ecc.to(dtype), peak.to(dtype), resp.to(dtype)
    # sizes at the floor and ceiling of the blob's cap: the closest calls
    cap = STEP.run("reference", size, ecc, peak, resp if response else None, params).cap.double()
    at = (torch.rand(n, generator=g) < 0.1) & torch.isfinite(cap) & (cap.abs() < 1e7)
    up = torch.rand(n, generator=g) < 0.5
    size[at] = torch.where(up[at], cap[at].ceil(), cap[at].floor()).clamp_min(0).long()
    return size.to(size_dtype), ecc, peak, resp if response else None


def _to(device, *xs):
    return [x.to(device) if x is not None else None for x in xs]


def _stats(size, ecc, peak, resp):
    z = torch.zeros(size.shape[0], dtype=ecc.dtype, device=ecc.device)
    zi = torch.zeros_like(size)
    return blobs.BlobStats(
        label_id=zi, size=size, row_centroid=z, col_centroid=z, bbox_r0=zi, bbox_r1=zi, bbox_c0=zi,
        bbox_c1=zi, intensity_sum=z, intensity_sigma=z, intensity_max=z, z_max=z, log_bf_sum=z,
        posterior_mean=z, eccentricity=ecc, peakedness=peak, background_sum=z, response_max=resp,
    )


# -- the old functions, verbatim ------------------------------------------------------------


def _old_footprint_cap(response_max, scale, threshold, tolerance):
    ratio = (response_max / threshold).clamp_min(1.0)
    return tolerance * 2.0 * math.pi * scale * scale * torch.log(ratio)


def _old_filter_blobs(stats, size_min=2, size_max=30, eccentricity_max=5.0, peakedness_min=1.2,
                      footprint_scale=None, threshold=None, footprint_tolerance=4.0):
    if size_min < 1:
        raise ValueError("size_min must be >= 1")
    if footprint_tolerance <= 0:
        raise ValueError("footprint_tolerance must be positive")
    cap = torch.full_like(stats.size, size_max)
    if footprint_scale is not None and threshold is not None and threshold > 0 and stats.response_max is not None:
        cap = torch.maximum(
            cap.to(stats.response_max.dtype),
            _old_footprint_cap(stats.response_max, footprint_scale, threshold, footprint_tolerance),
        )
    return (
        (stats.size >= size_min)
        & (stats.size <= cap)
        & (stats.eccentricity <= eccentricity_max)
        & (stats.peakedness >= peakedness_min)
    )


# -- comparison -------------------------------------------------------------------------------


def _check(ref: Out, out: Out, size, params, label=""):
    """keep: exact but for near-ties of size and cap; cap: Close, with inf and
    NaN in the same places. Returns (cap error as a fraction of tolerance, ties)."""
    assert out.keep.dtype == torch.bool and out.keep.shape == ref.keep.shape
    assert out.cap.dtype == ref.cap.dtype and out.cap.shape == ref.cap.shape
    r, o = ref.cap.double().cpu(), out.cap.double().cpu()
    finite = torch.isfinite(r)
    assert torch.equal(torch.isnan(r), torch.isnan(o)), f"{label}: NaN caps differ"
    assert torch.equal(r[torch.isinf(r)], o[torch.isinf(r)]), f"{label}: infinite caps differ"
    res = Close()(r[finite], o[finite])
    assert res["failed"] == 0, (label, res)
    bad = (ref.keep != out.keep).cpu()
    ties = int(bad.sum())
    if ties:
        s = size.cpu()[bad].double()
        c = r[bad]
        near = (s - c).abs() <= 1e-4 * c.abs()
        assert bool(near.all()), (
            f"{label}: keep differs away from a tie at {bad.nonzero().flatten()[~near][:10].tolist()}"
        )
    return res["max_of_tol"], ties


# -- the reference --------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("response", [True, False])
def test_reference_is_the_old_filter_bit_for_bit(name, dtype, response):
    params = PARAMS[name]
    size, ecc, peak, resp = _blobs(20000, seed=1, dtype=dtype, response=response, params=params)
    ref = STEP.run("reference", size, ecc, peak, resp, params)
    stats = _stats(size, ecc, peak, resp)
    assert torch.equal(ref.keep, _old_filter_blobs(stats, **params._asdict()))
    assert ref.cap.dtype == dtype
    if constants(params, response).footprint:
        old = torch.maximum(
            torch.full_like(size, params.size_max).to(dtype),
            _old_footprint_cap(resp, params.footprint_scale, params.threshold, params.footprint_tolerance),
        )
        torch.testing.assert_close(ref.cap, old, rtol=0, atol=0, equal_nan=True)
    else:
        assert bool((ref.cap == float(params.size_max)).all())


def test_facades_keep_their_signatures_and_results():
    params = PARAMS["footprint"]
    size, ecc, peak, resp = _blobs(5000, seed=2, params=params)
    stats = _stats(size, ecc, peak, resp)
    kw = params._asdict()
    with use_backends("reference"):
        assert torch.equal(blobs.filter_blobs(stats, **kw), _old_filter_blobs(stats, **kw))
        assert torch.equal(blobs.filter_blobs(stats), _old_filter_blobs(stats))
    assert "filter_blobs/reference" in steps.counters()["calls"]
    torch.testing.assert_close(
        blobs.footprint_cap(resp, 2.4, 5.0, 4.0), _old_footprint_cap(resp, 2.4, 5.0, 4.0),
        rtol=0, atol=0, equal_nan=True,
    )


@pytest.mark.parametrize("backend", ["reference", *KERNELS])
def test_bad_parameters_raise_on_every_backend(backend):
    size, ecc, peak, resp = _to(DEVICE[backend], *_blobs(10))
    for bad in (Params(size_min=0), Params(footprint_tolerance=0.0, footprint_scale=1.0, threshold=1.0)):
        with pytest.raises(ValueError):
            STEP.run(backend, size, ecc, peak, resp, bad)
    with use_backends("reference"), pytest.raises(ValueError, match="size_min"):
        blobs.filter_blobs(_stats(*_blobs(3)), size_min=0)


def test_replay_adapters_give_the_recorded_forms():
    params = PARAMS["footprint"]
    size, ecc, peak, resp = _blobs(3000, seed=3, params=params)
    stats = _stats(size, ecc, peak, resp)
    kw = dict(size_min=2, size_max=30, eccentricity_max=5.0, peakedness_min=1.2, footprint_scale=2.4, threshold=5.0)
    assert torch.equal(adapters.filter_blobs_reference(stats, **kw), _old_filter_blobs(stats, **kw))
    torch.testing.assert_close(
        adapters.footprint_cap_reference(resp, 2.4, 5.0, 4.0), _old_footprint_cap(resp, 2.4, 5.0, 4.0),
        rtol=0, atol=0, equal_nan=True,
    )


def test_kernels_refuse_only_dtypes_and_gradients():
    from probixi.steps.filter_blobs import rust, triton

    def huge(dtype):  # a size no kernel may refuse: an expanded view allocates nothing
        return torch.ones(1, dtype=dtype).expand(10**10)

    size, f, d = huge(torch.int64), huge(torch.float32), huge(torch.float64)
    for module in (triton, rust):
        p = Params()
        assert module.accepts(size, f, f, f, p).mask is None
        assert module.accepts(size, f, f, None, p).mask is None
        assert module.accepts(huge(torch.int32), d, d, d, p).mask is None
        assert module.accepts(torch.ones(0, dtype=torch.int64), torch.ones(0), torch.ones(0), None, p).mask is None
        assert module.accepts(size, huge(torch.float16), huge(torch.float16), None, p).mask is False
        assert module.accepts(f, f, f, None, p).mask is False
        assert module.accepts(size, f, d, None, p).mask is False
        assert module.accepts(size, f, f, d, p).mask is False
        g = torch.ones(3, requires_grad=True)
        assert module.accepts(torch.ones(3, dtype=torch.int64), g, g, None, p).mask is False


# -- the kernels --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KERNELS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kernel_matches_the_reference(kind, dtype):
    # every parameter set, with and without responses, 0 to 100,003 blobs
    worst, ties, n_all = {}, 0, 0
    for name, params in PARAMS.items():
        for response in (True, False):
            for n, seed in ((0, 0), (1, 1), (7, 2), (1000, 3), (100_003, 4)):
                x = _to(DEVICE[kind], *_blobs(n, seed=seed, dtype=dtype, response=response, params=params))
                ref = STEP.run("reference", *x, params)
                out = STEP.run(kind, *x, params)
                assert out.keep.device == x[0].device and out.cap.device == x[0].device
                err, t = _check(ref, out, x[0], params, f"{kind} {name} response={response} n={n}")
                key = f"{name}{'' if response else '/none'}"
                worst[key], ties, n_all = max(worst.get(key, 0.0), err), ties + t, n_all + n
    print(f"\n{kind} {dtype}: {ties} ties in {n_all} blobs; cap max of tol: "
          + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))


@pytest.mark.parametrize("kind", KERNELS)
def test_kernel_takes_millions_of_blobs(kind):
    # 2.5 M blobs, sizes to 10^7: far beyond the old blob kernel's caps (1024
    # blobs, 2048 pixels each); one launch or one pool call, no chunking by the caller
    params = PARAMS["footprint"]
    size, ecc, peak, resp = _to(DEVICE[kind], *_blobs(2_500_000, seed=5, params=params))
    ref = STEP.run("reference", size, ecc, peak, resp, params)
    out = STEP.run(kind, size, ecc, peak, resp, params)
    err, ties = _check(ref, out, size, params, f"{kind} 2.5M")
    print(f"\n{kind} 2.5M blobs: cap max {err:.3g} of tol, {ties} ties, {int(ref.keep.sum())} kept")


@pytest.mark.parametrize("kind", KERNELS)
def test_kernel_takes_int32_sizes_strided_and_2d_inputs(kind):
    params = PARAMS["cuts"]
    size, ecc, peak, resp = _blobs(20000, seed=6, size_dtype=torch.int32, params=params)
    size, ecc, peak, resp = _to(DEVICE[kind], size, ecc, peak, resp)
    ecc2 = torch.stack([ecc, ecc], 1)[:, 0]  # strided views
    resp2 = torch.stack([resp, resp], 1)[:, 1]
    assert not ecc2.is_contiguous()
    ref = STEP.run("reference", size, ecc2, peak, resp2, params)
    out = STEP.run(kind, size, ecc2, peak, resp2, params)
    _check(ref, out, size, params, f"{kind} int32 strided")
    shape = (100, 200)
    ref = STEP.run("reference", *(x.reshape(shape) for x in (size, ecc, peak, resp)), params)
    out = STEP.run(kind, *(x.reshape(shape) for x in (size, ecc, peak, resp)), params)
    assert out.keep.shape == shape and out.cap.shape == shape
    _check(Out(ref.keep.flatten(), ref.cap.flatten()), Out(out.keep.flatten(), out.cap.flatten()), size, params)


@pytest.mark.parametrize("kind", KERNELS)
def test_footprint_cap_through_the_kernel(kind):
    resp = torch.tensor([1.0, math.e, math.e**2, 0.1, -1.0, 0.0, math.inf, math.nan, 7.5e4])
    resp = resp.to(DEVICE[kind])
    for fn in (getattr(adapters, f"footprint_cap_{kind}"), adapters.footprint_cap_reference):
        cap = fn(resp, 2.0, 1.0, 1.0)
        want = _old_footprint_cap(resp, 2.0, 1.0, 1.0)
        torch.testing.assert_close(cap, want, rtol=1e-4, atol=1e-6, equal_nan=True)
    assert float(getattr(adapters, f"footprint_cap_{kind}")(resp, 2.0, 1.0, 1.0)[3]) == 0.0


@pytest.mark.parametrize("kind", KERNELS)
def test_the_plan_runs_the_kernel_through_the_facade(kind):
    params = PARAMS["footprint"]
    stats = _stats(*_to(DEVICE[kind], *_blobs(4000, seed=7, params=params)))
    with use_env(Env()):  # this machine
        keep = blobs.filter_blobs(stats, **params._asdict())
    assert f"filter_blobs/{kind}" in steps.counters()["calls"]
    assert steps.counters()["fallbacks"] == []
    with use_backends("reference"):
        assert torch.equal(keep, blobs.filter_blobs(stats, **params._asdict()))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("backend", ["reference", "triton"])
def test_no_host_sync_on_cuda(backend):
    params = PARAMS["footprint"]
    size, ecc, peak, resp = _to("cuda", *_blobs(10000, seed=8, params=params))
    STEP.run(backend, size, ecc, peak, resp, params)  # compile first
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = STEP.run(backend, size, ecc, peak, resp, params)
        out_none = STEP.run(backend, size, ecc, peak, None, Params())
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert out.keep.shape == (10000,) and out_none.cap.shape == (10000,)


def test_reference_without_the_kernel_is_a_counted_fallback():
    size, ecc, peak, resp = _blobs(10)
    with use_env(Env(native="probixi_native is not installed")):
        with pytest.warns(FallbackWarning, match="probixi_native is not installed"):
            STEP(size, ecc, peak, resp, Params())
    f = steps.counters()["fallbacks"]
    assert f == [dict(step="filter_blobs", backend="rust", device="cpu",
                      reason="probixi_native is not installed", items=10)]
