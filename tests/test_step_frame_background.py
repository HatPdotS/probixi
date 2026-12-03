"""frame_background: the torch reference against the former ``_frame_models``
and against the Triton (CUDA) and Rust (CPU) kernels.

Synthetic file models and frames: a radial background with Poisson noise,
Bragg spots above the cap, shadowed and masked pixels, rings too thin to be
good. Edge cases: no frames, one frame, no pixels, frames one pixel high or
wide (narrower than the annulus), every pixel masked or above the cap, ring
ids in scrambled order (runs of one pixel) and all in one ring, many more
rings than pixels use, no Fisher step and three, an inner radius of 0 and
one beyond the outer, a gain of 0, NaN and infinities on masked pixels, and
frames far beyond any chunk of the kernels (with the chunk sizes lowered too).

Tolerances are the step's (docs/design/step-backends.md §9): every field
Close (rtol 1e-4, atol 1e-4 x the field's RMS). The measured errors, as a
fraction of the tolerance, are printed by the last test (``-s``).
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path

import pytest
import torch

from probixi import steps
from probixi.steps import FallbackWarning
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.frame_background import Out, Params, params_of

CUDA = torch.cuda.is_available()
WHY_NOT_NATIVE = has("frame_background_f32")
STEP = steps.get("frame_background")
FIELDS = Out._fields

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


# -- synthetic file models and frames ----------------------------------------------------------


def make(B=3, H=48, W=56, *, seed=0, dtype=torch.float32, gain=2.0, ring_width=2.0, extra_bins=3,
         masked=0.05, spots=6, constants=None, device="cpu"):
    """Keyword arguments of one call, as recorded: a file model and B frames."""
    g = torch.Generator().manual_seed(seed)
    f64 = torch.float64
    P = H * W
    yy, xx = torch.meshgrid(torch.arange(H, dtype=f64), torch.arange(W, dtype=f64), indexing="ij")
    r = ((yy - 0.37 * H) ** 2 + (xx - 0.58 * W) ** 2).sqrt().flatten()
    bins = (r / ring_width).floor().long()
    n_bins = (int(bins.max()) + 1 if P else 0) + extra_bins
    # response: polarisation-like modulation, a shadow, a few dead pixels
    s = 0.8 + 0.4 * torch.rand(P, generator=g, dtype=f64)
    if P:
        s[torch.rand(P, generator=g, dtype=f64) < 0.02] = 0.0
    read = 0.5 + torch.rand(P, generator=g, dtype=f64)
    rb = torch.arange(n_bins, dtype=f64)
    reference = 40.0 * torch.exp(-rb / 15.0) + 4.0 + 3.0 * torch.exp(-((rb - 12.0) / 3.0) ** 2)
    levels = 0.6 + 0.8 * torch.rand(B, generator=g, dtype=f64)
    mean = s * reference[bins] * levels[:, None]
    x = torch.poisson(mean / gain if gain > 0 else mean, generator=g) * (gain if gain > 0 else 1.0)
    x = x + read.sqrt() * torch.randn((B, P), generator=g, dtype=f64)
    if P and spots:
        hit = torch.randint(0, P, (B, spots), generator=g)
        x.scatter_add_(1, hit, 400.0 + 600.0 * torch.rand((B, spots), generator=g, dtype=f64))
    cap = s * reference[bins] * 2.5 + 30.0
    valid = torch.rand(P, generator=g, dtype=f64) >= masked
    if H > 4:
        valid.view(H, W)[H // 2] = False  # a dead row
    live = valid & (s > 0.05)
    ring_pixels = torch.zeros(n_bins, dtype=f64).index_add_(0, bins, live.to(f64))
    good = ring_pixels >= 20
    ring_info = torch.zeros(n_bins, dtype=f64).index_add_(0, bins, s * s * live.to(f64))
    weight = torch.rand(P, generator=g, dtype=f64)
    kwargs = dict(
        x=x.to(dtype), s=s.to(dtype), read=read.to(dtype), gain=float(gain), bins=bins, n_bins=n_bins,
        cap=cap.to(dtype), good=good, ring_info=ring_info, weight=weight.to(dtype),
        reference_profile=reference, valid_mask=valid.view(H, W),
        constants=constants if constants is not None else Params(),
    )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}


def _scramble(kw, seed=1):
    # ring ids in random order: every run of equal ids is one pixel long
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(kw["n_bins"], generator=g).to(kw["bins"].device)
    out = dict(kw, bins=perm[kw["bins"]])
    out["good"] = kw["good"][perm.argsort()]
    out["ring_info"] = kw["ring_info"][perm.argsort()]
    out["reference_profile"] = kw["reference_profile"][perm.argsort()]
    return out


def _one_ring(kw):
    n = kw["bins"].numel()
    return dict(kw, bins=torch.zeros_like(kw["bins"]), n_bins=1, good=torch.ones(1, dtype=torch.bool),
                ring_info=torch.full((1,), float(max(n, 1)), dtype=torch.float64),
                reference_profile=torch.full((1,), 10.0, dtype=torch.float64))


def _nonfinite(kw):
    x = kw["x"].clone()
    invalid = (~kw["valid_mask"].flatten()).nonzero().flatten()
    x[0, invalid[:3]] = float("nan")
    x[-1, invalid[3:5]] = float("inf")
    x[-1, invalid[5:6]] = -float("inf")
    return dict(kw, x=x)


#: name -> keyword arguments of make, and a change of the result
CASES = {
    "typical": (dict(), None),
    "one frame": (dict(B=1), None),
    "no frames": (dict(B=0), None),
    "no pixels": (dict(H=0, W=7), None),
    "one row": (dict(H=1, W=300, masked=0.0), None),
    "one column": (dict(H=211, W=1), None),
    "small frame": (dict(H=3, W=5), None),
    "all masked": (dict(masked=1.0), None),
    "all above the cap": (dict(), lambda kw: dict(kw, cap=torch.full_like(kw["cap"], -1e30))),
    "scrambled rings": (dict(), _scramble),
    "one ring": (dict(), _one_ring),
    "many empty rings": (dict(extra_bins=5000), None),
    "no fisher step": (dict(constants=Params(frame_steps=0)), None),
    "three fisher steps": (dict(constants=Params(frame_steps=3)), None),
    "inner 0": (dict(constants=Params(local_inner=0, local_outer=2)), None),
    "inner beyond outer": (dict(constants=Params(local_inner=5, local_outer=2)), None),
    "outer 0": (dict(constants=Params(local_inner=0, local_outer=0)), None),
    "gain 0": (dict(gain=0.0), None),
    "low counts": (dict(gain=40.0), lambda kw: dict(kw, read=kw["read"] * 0.01)),
    "recorded constants": (dict(constants=dict(FRAME_STEPS=1, HUBER_K=4.0, CLIP_K=5.0, LOCAL_INNER=4,
                                               LOCAL_OUTER=9, RING_STEPS=2)), None),
    "nonfinite on masked pixels": (dict(), _nonfinite),
}


def case(name, dtype, device):
    kwargs, change = CASES[name]
    kw = make(dtype=dtype, **kwargs)
    if change is not None:
        kw = change(kw)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kw.items()}


def check_close(ref: Out, out: Out, key=None, case_name=""):
    res = compare(ref, out, STEP.compare)
    for field in FIELDS:
        r = res[field]
        assert r["failed"] == 0, (field, r)
        if key is not None:
            old = MEASURED.get((*key, field), (0.0, ""))
            if r.get("max_of_tol", 0.0) >= old[0]:
                MEASURED[(*key, field)] = (r.get("max_of_tol", 0.0), case_name)
    for a, b in zip(ref, out):
        assert a.shape == b.shape and a.dtype == b.dtype and a.device.type == b.device.type
    return res


# -- the step against the function it replaces ---------------------------------------------------


def _former(kw):
    """``FrameRadialNoise._frame_models`` as it was, on the same inputs."""
    from probixi.peakfinding.noise import radial_frame as rf

    p = params_of(kw["constants"])
    x = kw["x"]
    model = dict(bins=kw["bins"], n_bins=kw["n_bins"], s=kw["s"], read=kw["read"], gain=kw["gain"],
                 cap=kw["cap"])
    valid = kw["valid_mask"]
    w = valid.reshape(-1)
    with torch.no_grad():
        saved = (rf.HUBER_K, rf.CLIP_K, rf.LOCAL_INNER, rf.LOCAL_OUTER)
        rf.HUBER_K, rf.CLIP_K, rf.LOCAL_INNER, rf.LOCAL_OUTER = p.huber_k, p.clip_k, p.local_inner, p.local_outer
        try:
            prof = rf.FrameRadialNoise._ring_fit(x, model, w, iters=p.frame_steps, full=False)[0]
            good = kw["good"]
            ref = kw["reference_profile"].to(prof)
            info = kw["ring_info"].to(prof) * good
            level = (prof * info).sum(1) / (ref * info).sum().clamp_min(1e-30)
            prof = torch.where(good, prof, ref * level[:, None])
            prior = kw["s"] * prof[:, kw["bins"]]
            G = kw["gain"]
            var = (kw["read"] + G * prior.clamp_min(0.0)).clamp_min(1e-12)
            H, W = valid.shape
            ell, _ = rf.FrameRadialNoise._local((x - prior).view(-1, H, W), valid, var.sqrt().view(-1, H, W))
            mean = prior + kw["weight"] * ell.flatten(1)
            photons = (prior * w).sum(1) / G if G > 0 else torch.zeros_like(level)
            sigma = torch.where(photons > 0, level / photons.clamp_min(1e-30).sqrt(), 0.0)
        finally:
            rf.HUBER_K, rf.CLIP_K, rf.LOCAL_INNER, rf.LOCAL_OUTER = saved
    return Out(mean, var, prof, level, sigma)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("name", ["typical", "one frame", "scrambled rings", "many empty rings",
                                  "three fisher steps", "low counts", "all masked", "nonfinite on masked pixels"])
def test_reference_is_the_former_frame_models(name, dtype):
    kw = case(name, dtype, "cpu")
    ref = STEP.run("reference", **kw)
    before = _former(kw)
    for field, a, b in zip(FIELDS, ref, before):
        assert torch.equal(a.isnan(), b.isnan()), field
        assert torch.equal(a.nan_to_num(), b.nan_to_num()), field


def test_frame_radial_noise_runs_the_step():
    from probixi.peakfinding.noise.radial_frame import FrameRadialNoise

    kw = make(B=4, H=40, W=44)
    H, W = kw["valid_mask"].shape
    noise = FrameRadialNoise((H, W), beam_center=(0.37 * H, 0.58 * W))
    noise._radial = dict(s=kw["s"], read=kw["read"], gain=kw["gain"], bins=kw["bins"], n_bins=kw["n_bins"],
                         cap=kw["cap"], good=kw["good"], ring_info=kw["ring_info"], weight=kw["weight"])
    noise._reference_profile = kw["reference_profile"]
    noise.valid_mask = kw["valid_mask"].clone()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FallbackWarning)  # no Rust kernel on this machine
        got = noise._frame_models(kw["x"])
    calls = steps.counters()["calls"]
    assert any(k.startswith("frame_background/") for k in calls), calls
    want = _former(kw)
    check_close(want, Out(*got))
    # prepare installs each frame's model, observe hands it to the pixel view
    views = kw["x"].view(4, H, W).unbind(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FallbackWarning)
        means, variances = noise.prepare(kw["x"].view(4, H, W), views)
        noise.observe(views[2])
    assert torch.allclose(noise.pixel.mean_.flatten(), want.mean[2], rtol=1e-5, atol=1e-5)
    assert torch.allclose(noise.pixel.M2_.flatten(), want.var[2], rtol=1e-5, atol=1e-5)
    assert noise.frame_scale == pytest.approx(float(want.level[2]), rel=1e-5)


def test_fit_radial_then_frame_models_on_simulated_frames():
    # the whole batch-level path: fit a file model, then the frames' models through the step
    from probixi.peakfinding.noise.radial_frame import FrameRadialNoise

    H, W, n = 64, 72, 24
    g = torch.Generator().manual_seed(5)
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32),
                            indexing="ij")
    r = ((yy - 30.0) ** 2 + (xx - 35.0) ** 2).sqrt()
    base = 30.0 * torch.exp(-r / 20.0) + 3.0
    levels = 0.7 + 0.6 * torch.rand(n, generator=g)
    frames = torch.poisson(base[None] * levels[:, None, None], generator=g)
    noise = FrameRadialNoise((H, W), beam_center=(30.0, 35.0))
    centre = frames.mean(0)
    spread = frames.std(0)
    noise.fit_radial(lambda idx: frames[list(idx)], n, centre + 6 * spread + 5, centre, spread, batch=8)
    x = frames[:5].reshape(5, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FallbackWarning)
        got = Out(*noise._frame_models(x))
    p = noise._radial
    kw = dict(x=x, s=p["s"], read=p["read"], gain=p["gain"], bins=p["bins"], n_bins=p["n_bins"], cap=p["cap"],
              good=p["good"], ring_info=p["ring_info"], weight=p["weight"],
              reference_profile=noise._reference_profile, valid_mask=noise.valid_mask, constants=Params())
    check_close(_former(kw), got)
    assert torch.isfinite(got.mean).all() and (got.var > 0).all()
    assert torch.allclose(got.level, levels[:5] / levels.mean(), rtol=0.1)


# -- contract ------------------------------------------------------------------------------------------


def test_params_from_the_recorded_constants():
    rec = dict(FRAME_STEPS=2, HUBER_K=3.5, CLIP_K=6.0, LOCAL_INNER=3, LOCAL_OUTER=8, RING_STEPS=2)
    assert params_of(rec) == Params(2, 3.5, 6.0, 3, 8)
    assert params_of(None) == Params() == Params(1, 4.0, 5.0, 4, 9)
    assert params_of((1, 4.0, 5.0, 4, 9)) == Params()
    with pytest.raises(ValueError, match=">= 0"):
        params_of(Params(local_inner=-1))


def test_check_refuses_shapes_and_tensor_scalars():
    kw = make(B=2, H=8, W=9)
    with pytest.raises(ValueError, match="pixels"):
        STEP.run("reference", **dict(kw, valid_mask=kw["valid_mask"][:, :8]))
    with pytest.raises(ValueError, match="s must be"):
        STEP.run("reference", **dict(kw, s=kw["s"][:-1]))
    with pytest.raises(ValueError, match="good must be"):
        STEP.run("reference", **dict(kw, n_bins=kw["n_bins"] + 1))
    with pytest.raises(ValueError, match="Python numbers"):
        STEP.run("reference", **dict(kw, gain=torch.tensor(2.0)))


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_reference_shapes_dtypes_and_empty_inputs(dtype):
    for name in ("no frames", "no pixels", "one row", "one column", "small frame"):
        kw = case(name, dtype, "cpu")
        out = STEP.run("reference", **kw)
        B, P = kw["x"].shape
        nb = kw["n_bins"]
        assert [tuple(t.shape) for t in out] == [(B, P), (B, P), (B, nb), (B,), (B,)], name
        assert all(t.dtype == dtype for t in out), name
        assert all(torch.isfinite(t).all() for t in out), name


def test_reference_runs_on_cuda_like_cpu():
    if not CUDA:
        pytest.skip("needs CUDA")
    kw = case("typical", torch.float32, "cpu")
    ref = STEP.run("reference", **kw)
    kw_cuda = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
    check_close(ref, Out(*(t.cpu() for t in STEP.run("reference", **kw_cuda))))


# -- kernels against the reference ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("backend,device", BACKENDS)
def test_kernel_matches_the_reference(backend, device, name, dtype):
    kw = case(name, dtype, device)
    ref = STEP.run("reference", **kw)
    out = STEP.run(backend, **kw)
    check_close(ref, out, (backend, str(dtype).removeprefix("torch.")), name)


@pytest.mark.parametrize("backend,device", BACKENDS)
def test_kernel_is_repeatable(backend, device):
    kw = case("typical", torch.float32, device)
    a, b = STEP.run(backend, **kw), STEP.run(backend, **kw)
    check_close(a, b)


@pytest.mark.parametrize("backend,device", BACKENDS)
def test_kernel_takes_strided_and_mixed_dtype_inputs(backend, device):
    kw = case("typical", torch.float32, device)
    ref = STEP.run("reference", **kw)
    wide = torch.zeros((kw["x"].shape[0], 2 * kw["x"].shape[1]), dtype=torch.float32, device=device)
    wide[:, ::2] = kw["x"]
    mixed = dict(kw, x=wide[:, ::2], s=kw["s"].double(), weight=kw["weight"].double(),
                 bins=kw["bins"].int(), ring_info=kw["ring_info"].float())
    check_close(ref, STEP.run(backend, **mixed))


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("backend,device", BACKENDS)
def test_kernel_on_large_frames(backend, device, dtype):
    # 2 frames of 2100 x 2300 (4.8 M pixels each), 1000 rings, every pixel in some run
    kw = make(B=2, H=2100, W=2300, ring_width=1.5, dtype=dtype, spots=200, seed=3)
    kw = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
    ref = STEP.run("reference", **kw)
    out = STEP.run(backend, **kw)
    check_close(ref, out, (backend, str(dtype).removeprefix("torch.")), "large frames")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_chunks_frames_and_launches(monkeypatch):
    import probixi.steps.frame_background.triton as kernel_side

    kw = case("typical", torch.float32, "cuda")
    kw = dict(kw, x=torch.cat([kw["x"]] * 3))  # 9 frames
    ref = STEP.run("reference", **kw)
    P = kw["x"].shape[1]
    monkeypatch.setattr(kernel_side, "WORK", 2 * P + 1)  # two frames of scratch
    monkeypatch.setattr(kernel_side, "MAX_PROGRAMS", 5)  # a launch per few blocks of frames
    check_close(ref, STEP.run("triton", **kw), ("triton", "float32"), "chunked launches")
    monkeypatch.setattr(kernel_side, "AGGREGATE", False)  # one atomic per pixel
    check_close(ref, STEP.run("triton", **kw), ("triton", "float32"), "no run aggregation")


@pytest.mark.parametrize("backend,device", BACKENDS)
def test_dispatch_runs_the_kernel(backend, device):
    kw = case("typical", torch.float32, device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FallbackWarning)
        out = STEP(**kw)
    assert f"frame_background/{backend}" in steps.counters()["calls"]
    check_close(STEP.run("reference", **kw), out)
    # gradients are not the kernels' business: such a call goes to the reference
    with pytest.warns(FallbackWarning, match="gradients"):
        STEP(**dict(kw, x=kw["x"].clone().requires_grad_(True)))


# -- recorded calls (merlin7: bench/capture/batched/<set>/frame_background) --------------------------


def _records():
    root = Path(os.environ.get("PROBIXI_CAPTURE_ROOT", Path(__file__).resolve().parents[3] / "bench" / "capture"))
    return sorted((root / "batched").glob("*/frame_background/*.pt"))


@pytest.mark.parametrize("backend,device", [*BACKENDS, pytest.param("reference", "cuda", marks=pytest.mark.skipif(
    not CUDA, reason="needs CUDA"))])
def test_recorded_calls(backend, device):
    from probixi.steps.frame_background import replay

    records = _records()
    if not records:
        pytest.skip("no recorded calls here")
    for path in records:
        rec = torch.load(path, weights_only=False)
        kw = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in rec["kwargs"].items()}
        got = getattr(replay, backend)(**kw)
        del kw
        want = Out(*rec["out"])
        name = f"recorded {path.parents[1].name}/{path.name}"
        check_close(want, Out(*(t.cpu() for t in got)), (f"{backend} vs recorded", str(want.mean.dtype).removeprefix(
            "torch.")), name)
        del rec, got, want
        if CUDA:
            torch.cuda.empty_cache()


def test_zz_report_measured_errors():
    # the measured max error per (backend, dtype, field), as a fraction of the tolerance
    if not MEASURED:
        pytest.skip("no kernel ran here")
    lines = ["measured max error / tolerance (worst case):"]
    for (backend, dtype, field), (value, name) in sorted(MEASURED.items()):
        lines.append(f"  {backend:<22} {dtype:<8} {field:<8} {value:9.3g}   ({name})")
    print("\n" + "\n".join(lines))
