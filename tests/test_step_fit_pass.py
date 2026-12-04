"""fit_pass: the torch reference against the former fit_radial code, and the
Triton (CUDA) backend against the reference.

Synthetic file models and frames: a radial background with Poisson noise,
Bragg spots (coherent 3x3 patches), hot pixels (lone, in most frames),
shadowed and masked pixels, a dead row, two panels and a gap. Edge cases: no
frames, one frame, ring ids in scrambled order, every pixel in one ring, no
Fisher step and three, frames beyond one launch of the kernels.

Tolerances are the step's (docs/design/step-backends.md §9): ``profile``,
``sums``, ``local`` and ``rho`` Close (rtol 1e-4, atol 1e-4 x the field's RMS);
``lone`` counts are Ties: a pixel may differ only where, in some frame, the
reference's ``d`` sits within 1e-4 relative of ``hot_k`` or of a Bragg
threshold (the pixel or a neighbour it grows over).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from probixi import steps
from probixi.peakfinding.noise import radial_frame as rf
from probixi.steps._capture import Close
from probixi.steps.fit_pass import Out, Params
from probixi.steps.fit_pass.reference import _ring3, bragg_mask, fit_pass, local_of, ring_fit

CUDA = torch.cuda.is_available()
STEP = steps.get("fit_pass")
TIE = 1e-4


def make(B=4, H=40, W=52, *, seed=0, dtype=torch.float32, gain=2.0, ring_width=2.0, extra_bins=3,
         masked=0.05, spots=8, hot=6, device="cpu"):
    """Keyword arguments of one call (without ``last`` and ``constants``)."""
    g = torch.Generator().manual_seed(seed)
    f64 = torch.float64
    P = H * W
    yy, xx = torch.meshgrid(torch.arange(H, dtype=f64), torch.arange(W, dtype=f64), indexing="ij")
    r = ((yy - 0.37 * H) ** 2 + (xx - 0.58 * W) ** 2).sqrt().flatten()
    bins = (r / ring_width).floor().long()
    n_bins = (int(bins.max()) + 1 if P else 0) + extra_bins
    s = 0.8 + 0.4 * torch.rand(P, generator=g, dtype=f64)
    if P:
        s[torch.rand(P, generator=g, dtype=f64) < 0.02] = 0.0  # shadowed
    read = 0.5 + torch.rand(P, generator=g, dtype=f64)
    rb = torch.arange(n_bins, dtype=f64)
    reference = 40.0 * torch.exp(-rb / 15.0) + 4.0 + 3.0 * torch.exp(-((rb - 12.0) / 3.0) ** 2)
    levels = 0.6 + 0.8 * torch.rand(B, generator=g, dtype=f64)
    mean = s * reference[bins] * levels[:, None]
    x = torch.poisson(mean / gain, generator=g) * gain + read.sqrt() * torch.randn((B, P), generator=g, dtype=f64)
    x3 = x.view(B, H, W)
    for f in range(B):
        for _ in range(spots if H > 4 and W > 4 else 0):  # Bragg spots: coherent 3x3 patches
            y0 = int(torch.randint(1, H - 2, (1,), generator=g))
            x0 = int(torch.randint(1, W - 2, (1,), generator=g))
            x3[f, y0 - 1:y0 + 2, x0 - 1:x0 + 2] += 60.0 + 200.0 * torch.rand((3, 3), generator=g, dtype=f64)
    if P and hot:
        lone = torch.randint(0, P, (hot,), generator=g)
        x[:, lone] += 150.0 * (torch.rand((B, hot), generator=g, dtype=f64) < 0.8)  # in most frames
    cap = s * reference[bins] * 2.5 + 30.0
    valid = torch.rand(P, generator=g, dtype=f64) >= masked
    if H > 4:
        valid.view(H, W)[H // 2] = False  # a dead row
    fitmask = valid & (s > 0.05)
    panel = torch.zeros((H, W), dtype=torch.int64)
    panel[:, W // 2:] = 1
    if W > 3:
        panel[:, W // 2 - 1] = -1  # a gap column
    kw = dict(x=x.to(dtype), s=s.to(dtype), read=read.to(dtype), cap=cap.to(dtype), fitmask=fitmask, bins=bins,
              n_bins=n_bins, gain=float(gain), valid_mask=valid.view(H, W), panel_map=panel)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kw.items()}


def _scramble(kw, seed=1):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(kw["n_bins"], generator=g).to(kw["bins"].device)
    return dict(kw, bins=perm[kw["bins"]])


def _one_ring(kw):
    return dict(kw, bins=torch.zeros_like(kw["bins"]), n_bins=1)


#: name -> (keyword arguments of make, a change of the call, constants)
CASES = {
    "typical": (dict(), None, Params()),
    "one frame": (dict(B=1), None, Params()),
    "no frames": (dict(B=0), None, Params()),
    "scrambled rings": (dict(), _scramble, Params()),
    "one ring": (dict(), _one_ring, Params()),
    "no fisher step": (dict(), None, Params(ring_steps=0)),
    "three fisher steps": (dict(), None, Params(ring_steps=3)),
    "many frames": (dict(B=40, H=24, W=30), None, Params()),
    "gain 7": (dict(gain=7.5, seed=3), None, Params()),
}


def _call(name, last, device):
    make_kw, change, constants = CASES[name]
    kw = make(**make_kw, device=device)
    if change is not None:
        kw = change(kw)
    return dict(kw, last=last, constants=constants)


# -- the reference is the former code -------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_ring_fit_is_the_former_ring_fit(dtype):
    kw = make(dtype=dtype)
    model = dict(bins=kw["bins"], s=kw["s"], read=kw["read"], gain=kw["gain"], n_bins=kw["n_bins"], cap=kw["cap"])
    former = rf.FrameRadialNoise._ring_fit(kw["x"], model, kw["fitmask"], iters=rf.RING_STEPS)
    now = ring_fit(kw["x"], kw["s"], kw["read"], kw["cap"], kw["fitmask"], kw["bins"], kw["n_bins"], kw["gain"],
                   rf.RING_STEPS, rf.HUBER_K)
    for a, b in zip(former, now):
        assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_bragg_and_local_are_the_former_ones(dtype):
    kw = make(dtype=dtype)
    B, H, W = kw["x"].shape[0], *kw["valid_mask"].shape
    _, mean, var, d, _ = ring_fit(kw["x"], kw["s"], kw["read"], kw["cap"], kw["fitmask"], kw["bins"],
                                  kw["n_bins"], kw["gain"], rf.RING_STEPS, rf.HUBER_K)
    d3 = (d * kw["fitmask"]).view(B, H, W)
    w = kw["valid_mask"].to(dtype)
    assert torch.equal(bragg_mask(d3, w, rf.BRAGG_K, rf.BRAGG_NEIGHBOUR_K), rf._bragg(d3, w))
    e, sd = (kw["x"] - mean).view(B, H, W), var.sqrt().view(B, H, W)
    former = rf.FrameRadialNoise._local(e, kw["valid_mask"], sd)
    clipped = torch.minimum(e, rf.CLIP_K * sd) * w
    for a, b in zip(former, local_of(clipped, w, rf.LOCAL_INNER, rf.LOCAL_OUTER)):
        assert torch.equal(a, b)


def test_reference_shapes_and_the_last_pass():
    kw = make()
    B, P = kw["x"].shape
    first = fit_pass(**kw, last=False)
    assert first.profile.shape == (B, kw["n_bins"]) and first.sums.shape == (7, P)
    assert first.lone.numel() == first.local.numel() == first.rho.numel() == 0
    last = fit_pass(**kw, last=True)
    assert last.lone.shape == (P,) and last.local.shape == (3, P) and last.rho.shape == (4, 4)
    assert torch.equal(first.profile, last.profile)
    # the Bragg spots are weighted out of the last pass: less weight in all
    assert float(last.sums[2].sum()) < float(first.sums[2].sum())
    # the hot pixels count as lone, the spots do not
    assert int((last.lone >= 3).sum()) > 0
    # every pair count is an integer, every correlation within [-1, 1]
    counts = last.rho[:, 3]
    assert torch.equal(counts, counts.round()) and bool((counts > 0).all())
    corr = last.rho[:, 0] / (last.rho[:, 1] * last.rho[:, 2]).sqrt()
    assert bool((corr.abs() <= 1).all())


def test_reference_no_frames():
    out = fit_pass(**make(B=0), last=True)
    assert out.profile.shape[0] == 0 and float(out.sums.abs().sum()) == 0.0
    assert float(out.lone.sum()) == 0.0 and float(out.rho.abs().sum()) == 0.0


# -- the Triton backend against the reference ----------------------------------------------------


def _lone_ties(kw, p: Params) -> torch.Tensor:
    # (Px,) pixels whose lone count may differ: in some frame the reference's d at
    # hot_k, or the Bragg test at a threshold on the pixel or a neighbour it grows over
    x = kw["x"].double()
    B, P = x.shape
    H, W = kw["valid_mask"].shape
    _, _, _, d, _ = ring_fit(x, kw["s"].double(), kw["read"].double(), kw["cap"].double(), kw["fitmask"],
                             kw["bins"], kw["n_bins"], kw["gain"], p.ring_steps, p.huber_k)
    d3 = (d * kw["fitmask"]).view(B, H, W)
    w = kw["valid_mask"].double()
    k = _ring3(d3)
    nm = F.conv2d((d3 * w).unsqueeze(1), k, padding=1).squeeze(1) / F.conv2d(w[None, None], k, padding=1)[0, 0].clamp_min(1.0)
    near = ((d3 - p.bragg_k).abs() <= TIE * p.bragg_k) | ((nm - p.bragg_neighbour_k).abs() <= TIE * p.bragg_neighbour_k)
    grown = F.max_pool2d(near.unsqueeze(1).double(), 3, stride=1, padding=1).squeeze(1) > 0
    hot = (d3 - p.hot_k).abs() <= TIE * p.hot_k
    return (grown | hot).any(0).flatten()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("name", list(CASES))
def test_triton_matches_reference(name, last):
    call = _call(name, last, "cuda")
    ref = STEP.run("reference", **call)
    out = STEP.run("triton", **call)
    assert isinstance(out, Out)
    for field in ("profile", "sums", "local", "rho"):
        r, o = getattr(ref, field), getattr(out, field)
        assert r.shape == o.shape, field
        if r.numel():
            res = Close()(r, o)
            assert res["failed"] == 0, f"{name} last={last} {field}: {res}"
    assert ref.lone.shape == out.lone.shape
    if last and ref.lone.numel():
        differ = (ref.lone != out.lone).cpu()
        ties = _lone_ties({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in call.items()},
                          call["constants"])
        assert int((differ & ~ties).sum()) == 0, f"{name}: lone differs off a tie at {int((differ & ~ties).sum())} px"


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_float64_goes_to_the_reference():
    from probixi.steps.fit_pass import triton as backend

    call = _call("typical", True, "cuda")
    call["x"] = call["x"].double()
    assert backend.accepts(**call).mask is False


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_dispatch_on_cuda_runs_the_kernels():
    steps.reset_counters()
    STEP(**_call("typical", True, "cuda"))
    calls = steps.counters()["calls"]
    assert calls.get("fit_pass/triton", {}).get("calls") == 1, calls
