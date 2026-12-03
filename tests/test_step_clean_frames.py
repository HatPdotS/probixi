"""clean_frames, the data cleaning step at load: the reference, the Triton kernel
(CUDA) and the Rust kernel (CPU), and its use in the batched pipeline's pass 1.

The step is a per-pixel test and a select, so every backend must agree with the
reference exactly (Exact on frames and ok).
"""

from __future__ import annotations

import pytest
import torch

from probixi import steps
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.clean_frames import STEP, Params, flag_maps

CUDA = torch.cuda.is_available()
RUST = has("clean_frames_f32") is None

FLAGS = [
    (slice(0, 40), slice(0, 50), "flag_lessthan", -30000),
    (slice(10, 20), slice(5, 25), "flag_equal", 7),
    (slice(10, 20), slice(5, 25), "flag_equal", 9),
    (slice(0, 40), slice(30, 50), "flag_morethan", 1000),
]


def _frames(dtype, B=3, H=40, W=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 2000, (B, H, W), generator=g)
    x[:, 3, 3] = -32768 if dtype.is_signed else 0
    x[1, 11:13, 6:9] = 7
    x[2, 15, 20] = 9
    x[0, 2, 40] = 1001
    if dtype.is_floating_point:
        x = x.to(dtype)
        x[0, 5, 5] = float("nan")
        x[1, 6, 6] = float("inf")
        x[2, 7, 7] = -float("inf")
        return x
    if not dtype.is_signed:
        x = x.abs()
    return x.to(dtype)


DTYPES = [torch.int16, torch.uint16, torch.int32, torch.uint32, torch.float32, torch.float64]


@pytest.fixture(autouse=True)
def _fresh():
    steps.reset_counters()
    yield
    steps.reset_counters()


def test_flag_maps_take_the_tightest_bound_and_one_map_per_equal_value():
    below, above, equal = flag_maps(FLAGS + [(slice(0, 5), slice(0, 5), "flag_lessthan", -100)], (40, 50))
    assert below[0, 0] == -100 and below[39, 49] == -30000
    assert above[0, 30] == 1000 and torch.isinf(above[0, 0])
    assert equal.shape == (2, 40, 50)
    assert equal[0, 10, 5] == 7 and equal[1, 10, 5] == 9 and torch.isnan(equal[0, 0, 0])
    with pytest.raises(ValueError):
        flag_maps([(slice(None), slice(None), "flag_sometimes", 1)], (4, 4))


@pytest.mark.parametrize("dtype", DTYPES)
def test_reference_marks_flagged_and_non_finite_pixels_and_fills_them(dtype):
    x = _frames(dtype)
    below, above, equal = flag_maps(FLAGS, (40, 50))
    fill = torch.full((40, 50), 0.25)
    out = STEP.run("reference", x, below, above, equal, fill, Params())
    ok = out.ok
    if dtype.is_signed:
        assert not ok[:, 3, 3].any()  # the sentinel
    assert not ok[1, 11:13, 6:9].any() and not ok[2, 15, 20] and not ok[0, 2, 40]
    if dtype.is_floating_point:
        assert not ok[0, 5, 5] and not ok[1, 6, 6] and not ok[2, 7, 7]
    assert torch.equal(out.frames[~ok], torch.full_like(out.frames[~ok], 0.25))
    assert torch.equal(out.frames[ok], x.to(torch.float32)[ok])
    # without a fill the values stay, only converted
    kept = STEP.run("reference", x, below, above, equal, None, Params())
    assert torch.equal(kept.ok, ok)
    assert torch.equal(torch.nan_to_num(kept.frames), torch.nan_to_num(x.to(torch.float32)))


def test_wide_integers_compare_exactly():
    # 0xFFFFFFFF and its neighbour differ in float64, not in float32
    x = torch.tensor([[[4294967295, 4294967294]]], dtype=torch.int64)
    below, above, equal = flag_maps([(slice(None), slice(None), "flag_equal", 4294967295)], (1, 2))
    assert STEP.run("reference", x, below, above, equal, None, Params()).ok.tolist() == [[[False, True]]]


def _cases(device):
    below, above, equal = flag_maps(FLAGS, (40, 50), device)
    none_b, none_a, none_e = flag_maps([], (40, 50), device)
    fill = torch.rand(40, 50, generator=torch.Generator().manual_seed(1)).to(device) * 10
    for dtype in DTYPES:
        x = _frames(dtype).to(device)
        for f in (fill, None):
            for out_dtype in ("float32", "float64"):
                yield f"{dtype}-{'fill' if f is not None else 'nofill'}-{out_dtype}", (x, below, above, equal, f, Params(out_dtype))
        yield f"{dtype}-noflags", (x, none_b, none_a, none_e, fill, Params())
    yield "empty", (torch.zeros((0, 40, 50), dtype=torch.int16, device=device), below, above, equal, fill, Params())
    big = torch.randint(-32768, 32767, (2, 1100, 1030), dtype=torch.int16).to(device)
    bb, ba, be = flag_maps([(slice(None), slice(None), "flag_lessthan", -30000)], (1100, 1030), device)
    yield "detector-size", (big, bb, ba, be, torch.zeros(1100, 1030, device=device), Params())


def _check(kind, device):
    for name, args in _cases(device):
        ref = STEP.run("reference", *args)
        out = STEP.run(kind, *args)
        # NaN frames (no fill) compare as equal values
        ref_f, out_f = torch.nan_to_num(ref.frames.cpu(), nan=1e30), torch.nan_to_num(out.frames.cpu(), nan=1e30)
        res = compare(type(ref)(ref_f, ref.ok.cpu()), type(out)(out_f, out.ok.cpu()), STEP.compare)
        assert all(v["failed"] == 0 for v in res.values()), (name, res)
        assert out.frames.dtype == getattr(torch, args[-1].dtype), name


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_matches_the_reference_exactly():
    _check("triton", "cuda")


@pytest.mark.skipif(not RUST, reason="probixi_native is not built")
def test_rust_matches_the_reference_exactly():
    _check("rust", "cpu")


def test_fit_batch_reference_level_ignores_missing_values():
    # pass 1 of the batched pipeline: a frame with a sentinel block must not move
    # the per-pixel reference level, and every later frame is read cleaned
    from probixi.batch import fit_batch
    from probixi.peakfinding.noise.model import NoiseModel

    H, W, n = 24, 30, 40
    g = torch.Generator().manual_seed(3)
    frames = torch.poisson(torch.full((n, H, W), 20.0), generator=g)
    dirty = frames.clone()
    dirty[7, 5:15, 10:20] = -32768
    dirty[30, 2, 2] = -32768
    flags = [(slice(None), slice(None), "flag_lessthan", -30000)]

    class Source:
        n_frames = n

        def __init__(self, data):
            self.data = data

        def decode(self, idx):
            return self.data[list(idx)].to(torch.int16)

    def centre_of(data):
        noise = NoiseModel((H, W), mode="online", robust_update=False, value_flags=flags)
        fit_batch(noise, Source(data), torch.float32)
        return noise.frame_fill

    clean, sentinel = centre_of(frames), centre_of(dirty)
    hit = torch.zeros(H, W, dtype=torch.bool)
    hit[5:15, 10:20] = True
    hit[2, 2] = True
    # untouched pixels: the same reference; touched ones: within the noise of one
    # frame fewer, and nowhere near the sentinel
    assert torch.equal(clean[~hit], sentinel[~hit])
    assert (sentinel[hit] - clean[hit]).abs().max() < 5.0
    assert float(sentinel.min()) > 0.0


def test_clean_returns_the_load_mask_of_a_cleaned_frame():
    # a frame cleaned at load keeps its mask: NoiseModel.clean returns it and the
    # frame as it is (filled), instead of testing the flags on the filled values
    from probixi.peakfinding.noise.model import NoiseModel

    flags = [(slice(None), slice(None), "flag_lessthan", -30000)]
    noise = NoiseModel((8, 9), mode="online", value_flags=flags)
    stack = torch.full((2, 8, 9), 5.0)
    ok = torch.ones((2, 8, 9), dtype=torch.bool)
    ok[1, 2:4, 3] = False
    views = stack.unbind(0)
    noise.remember_cleaned(views, ok.unbind(0))
    frame, mask = noise.clean(views[1])
    assert frame is views[1] and torch.equal(mask, ok[1])
    # a frame that was not cleaned at load is tested on its values, as before
    raw = torch.full((8, 9), 5.0)
    raw[0, 0] = -32768
    _, tested = noise.clean(raw)
    assert not tested[0, 0] and tested.sum() == 8 * 9 - 1


def test_missing_pixels_reach_peak_extraction_as_invalid():
    # through the batched pipeline's _prepared and the peak stream: each
    # PeakResult's mask (what integration reads as pixel_valid) leaves out the
    # pixels the cleaning step marked missing in that frame
    import types

    import sim
    from probixi.batch import BatchProbixi, clean
    from probixi.peakfinding.noise.calibrate import calibrate_noise
    from probixi.peakfinding.peaks.peakfinder import PeakFinder
    from probixi.peakfinding.noise.model import NoiseModel

    shape = (96, 96)
    flags = [(slice(None), slice(None), "flag_lessthan", -30000)]
    seed = sim.simulate_noise_frames(shape, 20, background=100.0, noise_sigma=10.0, seed=5)
    noise = NoiseModel(shape, mode="online", value_flags=flags)
    calibrate_noise(noise, [torch.from_numpy(f) for f in seed])
    finder = PeakFinder(noise)
    import numpy as np

    spots = np.array([[60.0, 60.0], [70.0, 20.0], [40.0, 80.0]])
    raw = torch.stack([
        torch.from_numpy(sim.render_frame(shape, spots, [6000.0] * 3, background=100.0, noise_sigma=10.0, seed=6 + k)).float()
        for k in range(3)
    ])
    raw[1, 10:20, 30:40] = -32768
    cleaned = clean(noise, raw, torch.float32, torch.full(shape, 100.0))
    host = types.SimpleNamespace(_noise=noise, _finder=None)
    views = BatchProbixi._prepared(host, cleaned.frames, cleaned.ok)
    results = list(finder.peak_stream(list(views)))
    assert not results[1].valid_mask[10:20, 30:40].any()
    assert results[0].valid_mask[10:20, 30:40].all() and results[2].valid_mask[10:20, 30:40].all()
    # and the filled pixels are not taken for signal
    assert cleaned.frames[1, 10:20, 30:40].eq(100.0).all()


def test_save_calibration_drops_the_cleaned_frames_masks(tmp_path):
    # rank 0 shares its calibration with torch.save: the weak references to the
    # frames cleaned at load must not go with it
    import types

    from probixi.batch import save_calibration
    from probixi.peakfinding.noise.model import NoiseModel

    noise = NoiseModel((6, 7), mode="online")
    stack = torch.zeros((2, 6, 7))
    noise.remember_cleaned(stack.unbind(0), torch.ones((2, 6, 7), dtype=torch.bool).unbind(0))
    host = types.SimpleNamespace(_noise=noise, _finder=None)
    save_calibration(host, str(tmp_path / "cal.pt"))
    assert noise._cleaned == () and (tmp_path / "cal.pt").exists()
