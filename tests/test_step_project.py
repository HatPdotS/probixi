"""project: q to detector positions. The torch reference against a per-item
oracle, and the Triton (CUDA) and Rust (CPU) kernels against the reference."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from probixi import steps
from probixi._env import Env, use_env
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.project import Out

CUDA = torch.cuda.is_available()
RUST = has("project_f32") is None

# [bc_row, bc_col, pix_A, clen_A, wavelength_A]
CONSTS = [1024.0, 1030.0, 75e-6 * 1e10, 0.12 * 1e10, 1.03]
INV = 1.0 / CONSTS[4]
NAN, INF = float("nan"), float("inf")
# q = 0, NaN and inf, rays that miss the plane (S_z < 0, = 0) and a grazing one (S_z clamped)
SPECIAL = [
    [0.0, 0.0, 0.0], [NAN, 0.0, 0.0], [0.0, 0.0, NAN], [INF, 0.0, 0.0], [0.0, -INF, 0.0],
    [0.0, 0.0, INF], [0.0, 0.0, -INF], [0.01, 0.02, -1.5 * INV], [0.01, 0.02, -INV],
    [1e-3, 1e-3, -INV * (1 - 1e-7)], [-0.2, 0.3, -0.05], [0.4, -0.4, -0.3],
]


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def _bases(kind: str, dtype=torch.float32, device="cpu") -> torch.Tensor:
    """(P, 10) panel bases: none, two flat halves, or an 8 x 8 grid of slightly
    rotated 256-pixel panels whose lab footprints overlap at the seams;
    "degenerate" puts a singular basis and a one-pixel panel before the grid."""
    if kind == "none":
        return torch.empty((0, 10), dtype=dtype, device=device)
    if kind == "two":
        rows = [[0, 1023, 0, 1029, -1030.0, -1024.0, 1.0, 0.0, 0.0, 1.0],
                [1024, 2047, 0, 1029, -1030.0, 6.0, 1.0, 0.0, 0.0, 1.0]]
        return torch.tensor(rows, dtype=dtype, device=device)
    rows, size, gap = [], 256, 4
    if kind == "degenerate":
        rows += [[0, 255, 0, 255, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0],  # fs = ss: det 0
                 [300, 300, 300, 300, 10.0, 10.0, 1.0, 0.0, 0.0, 1.0]]  # one pixel
    for a in range(8):
        for b in range(8):
            th = 0.02 * (((8 * a + b) % 5) - 2)
            c, s = math.cos(th), math.sin(th)
            min_ss, min_fs = a * size, b * size
            cx, cy = (b - 4) * (size + gap), (a - 4) * (size + gap)
            rows.append([min_ss, min_ss + size - 1, min_fs, min_fs + size - 1, cx, cy, c, s, -s, c])
    return torch.tensor(rows, dtype=dtype, device=device)


def _q(n: int, bases: torch.Tensor, seed: int = 0, special: bool = True) -> tuple[torch.Tensor, int, int]:
    """q (n + 4P + 12, 3): lifted from n positions on, between and off the
    panels; then every panel's four corners exactly (on the panel edges); then
    SPECIAL. Returns q, n and the number of corners."""
    dtype = bases.dtype
    consts = torch.tensor(CONSTS, dtype=dtype)
    lift = steps.get("lift")
    gen = torch.Generator().manual_seed(seed)
    pos = (torch.rand((n, 2), generator=gen, dtype=torch.float64) * 2148.0 - 50.0).to(dtype)
    parts = [lift.run("reference", pos, bases, consts).q]
    b = bases
    corners = torch.cat([torch.stack([b[:, i], b[:, j]], -1) for i in (0, 1) for j in (2, 3)])
    parts.append(lift.run("reference", corners, bases, consts).q)
    if special:
        parts.append(torch.tensor(SPECIAL, dtype=dtype))
    return torch.cat(parts), n, len(corners)


def _oracle(q: np.ndarray, bases: np.ndarray, consts: np.ndarray) -> np.ndarray:
    # one reflection at a time, in float64: the contract written out, with a
    # 2 x 2 solve in place of the reference's explicit inverse
    bc_row, bc_col, pix, clen, wl = consts
    inv = 1.0 / wl
    out = np.full((len(q), 2), np.nan)
    for i, qi in enumerate(q):
        S = qi / inv + np.array([0.0, 0.0, 1.0])
        with np.errstate(all="ignore"):
            t = clen / (S[2] if np.isnan(S[2]) else max(S[2], 1e-30))
            x, y = S[0] * t / pix, S[1] * t / pix
        if len(bases) == 0:
            out[i] = (y + bc_row, x + bc_col)
            continue
        if not S[2] > 0 or not (np.isfinite(x) and np.isfinite(y)):
            continue
        for b in bases:
            M = np.array([[b[6], b[8]], [b[7], b[9]]])
            if np.linalg.det(M) == 0:
                continue
            fs, ss = np.linalg.solve(M, np.array([x - b[4], y - b[5]]))
            if 0 <= fs <= b[3] - b[2] and 0 <= ss <= b[1] - b[0]:
                out[i] = (b[0] + ss, b[2] + fs)
                break
    return out


def _close(ref: torch.Tensor, out: torch.Tensor, what) -> dict:
    # infinities must agree exactly; Close takes the rest (inf - inf is NaN to it)
    ref, out = ref.cpu(), out.cpu()
    assert torch.equal(ref.isinf(), out.isinf()) and torch.equal(ref[ref.isinf()], out[out.isinf()]), what
    ref, out = ref.masked_fill(ref.isinf(), NAN), out.masked_fill(out.isinf(), NAN)
    res = compare(Out(ref), Out(out), steps.get("project").compare)["xy"]
    assert res["failed"] == 0, (what, res)
    return res


#: the largest error measured per (backend, dtype), as a fraction of the tolerance
MEASURED: dict = {}


def _check(ref: torch.Tensor, out: torch.Tensor, n_special: int, what, key=None) -> float:
    """The bulk as one field; each special reflection on its own, so that its
    extreme values neither set nor escape the bulk's tolerance. Returns the
    largest error as a fraction of the tolerance, and keeps it under ``key``."""
    m = len(ref) - n_special
    worst = _close(ref[:m], out[:m], what)["max_of_tol"] if m else 0.0
    for k in range(m, len(ref)):
        worst = max(worst, _close(ref[k : k + 1], out[k : k + 1], (what, SPECIAL[k - m]))["max_of_tol"])
    if key is not None:
        MEASURED[key] = max(MEASURED.get(key, 0.0), worst)
    return worst


# -- the reference ------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["none", "two", "grid", "degenerate"])
def test_reference_matches_a_per_reflection_oracle(kind):
    bases = _bases(kind, torch.float64)
    consts = torch.tensor(CONSTS, dtype=torch.float64)
    q, n, n_corners = _q(400, bases)
    ref = steps.get("project").run("reference", q, bases, consts).xy
    want = torch.from_numpy(_oracle(q.numpy(), bases.numpy(), consts.numpy()))
    # the corners sit exactly on panel edges, where the solve and the explicit
    # inverse may round to either side: they are the kernels' tests, not this one's
    keep = torch.ones(len(q), dtype=torch.bool)
    keep[n : n + n_corners] = False
    _check(want[keep], ref[keep], len(SPECIAL), kind, key="reference vs oracle, float64")
    assert ref[:n].isfinite().all() if kind == "none" else ref[:n].isnan().any(1).any()


def test_reference_round_trips_lift_and_takes_the_first_panel():
    bases = _bases("grid", torch.float64)
    consts = torch.tensor(CONSTS, dtype=torch.float64)
    gen = torch.Generator().manual_seed(5)
    # inside a panel, away from the seams where footprints overlap
    a, b = torch.randint(0, 8, (2, 2000), generator=gen)
    inner = torch.rand((2000, 2), generator=gen, dtype=torch.float64) * 200 + 28
    pos = torch.stack([a * 256 + inner[:, 0], b * 256 + inner[:, 1]], -1)
    lift, project = steps.get("lift"), steps.get("project")
    back = project.run("reference", lift.run("reference", pos, bases, consts).q, bases, consts).xy
    assert torch.allclose(back, pos, atol=1e-6)
    # two panels on one lab footprint: the first wins
    twin = torch.tensor([[0, 99, 0, 99, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                         [500, 599, 500, 599, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    q = lift.run("reference", torch.tensor([[10.0, 20.0]], dtype=torch.float64), twin[:1], consts).q
    assert torch.allclose(project.run("reference", q, twin, consts).xy, torch.tensor([[10.0, 20.0]], dtype=torch.float64))
    assert torch.allclose(project.run("reference", q, twin.flip(0), consts).xy, torch.tensor([[510.0, 520.0]], dtype=torch.float64))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_keeps_the_dtype_and_takes_no_reflections(dtype):
    project = steps.get("project")
    for kind in ("none", "grid"):
        bases = _bases(kind, dtype)
        consts = torch.tensor(CONSTS, dtype=dtype)
        assert project.run("reference", torch.empty((0, 3), dtype=dtype), bases, consts).xy.shape == (0, 2)
        one = project.run("reference", torch.zeros((1, 3), dtype=dtype), bases, consts).xy
        assert one.dtype == dtype and one.shape == (1, 2)


# -- the Rust kernel (CPU) ----------------------------------------------------------------------


@pytest.mark.skipif(not RUST, reason="probixi_native has no project_f32")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["none", "two", "grid", "degenerate"])
@pytest.mark.parametrize("n", [0, 1, 7, 100_003])
def test_rust_matches_the_reference(dtype, kind, n):
    project = steps.get("project")
    bases = _bases(kind, dtype)
    consts = torch.tensor(CONSTS, dtype=dtype)
    q, n_special = _q(n, bases)[0], len(SPECIAL)
    if n < 7:  # no reflections, or one
        q, n_special = q[:n], 0
    ref = project.run("reference", q, bases, consts).xy
    out = project.run("rust", q, bases, consts).xy
    assert out.dtype == dtype and out.shape == (len(q), 2)
    _check(ref, out, n_special, (dtype, kind, n), key=f"rust vs reference, {str(dtype)[6:]}")


@pytest.mark.skipif(not RUST, reason="probixi_native has no project_f32")
def test_rust_takes_millions_of_reflections_on_any_thread_count():
    import probixi_native

    bases = _bases("two", torch.float32)
    consts = torch.tensor(CONSTS)
    q = _q(3_000_001, bases, seed=4)[0]
    ref = steps.get("project").run("reference", q, bases, consts).xy
    args = (q.numpy(), bases.numpy(), consts.numpy())
    one = torch.from_numpy(probixi_native.project_f32(*args, 1))
    many = torch.from_numpy(probixi_native.project_f32(*args, 7))
    assert torch.equal(one.isnan(), many.isnan()) and torch.equal(one.nan_to_num(), many.nan_to_num())
    _check(ref, many, len(SPECIAL), "3M", key="rust vs reference, float32")


@pytest.mark.skipif(not RUST, reason="probixi_native has no project_f32")
def test_rust_takes_strided_inputs_and_refuses_bad_shapes():
    import probixi_native

    project = steps.get("project")
    bases = _bases("grid", torch.float64)
    consts = torch.tensor(CONSTS, dtype=torch.float64)
    q = _q(500, bases)[0]
    wide = torch.cat([q, q], 1)[:, ::2]  # a strided view
    assert not wide.is_contiguous()
    _check(project.run("reference", wide, bases, consts).xy, project.run("rust", wide, bases, consts).xy,
           len(SPECIAL), "strided", key="rust vs reference, float64")
    with pytest.raises(ValueError):
        probixi_native.project_f64(q[:, :2].contiguous().numpy(), bases.numpy(), consts.numpy(), 1)
    with pytest.raises(ValueError):
        probixi_native.project_f64(q.numpy(), bases[:, :9].contiguous().numpy(), consts.numpy(), 1)
    with pytest.raises(ValueError):
        probixi_native.project_f64(q.numpy(), bases.numpy(), consts[:4].numpy(), 1)


@pytest.mark.skipif(not RUST, reason="probixi_native has no project_f32")
def test_the_cpu_plan_runs_rust_and_q_to_detector_goes_through_it():
    from probixi.indexer.forward import q_to_detector
    from probixi.steps.project import rust

    bases = _bases("grid", torch.float32)
    consts = torch.tensor(CONSTS)
    q = _q(50, bases)[0]
    with use_env(Env(native=None)):
        steps.get("project")(q, bases, consts)
        q_to_detector(q, dict(beam_center=(CONSTS[0], CONSTS[1]), clen=0.12, pixel_size=75e-6, wavelength=1.03))
    assert steps.counters()["calls"]["project/rust"]["calls"] == 2
    assert rust.accepts(q.half(), bases, consts).mask is False
    assert rust.accepts(q, bases.double(), consts).mask is False
    assert rust.accepts(q.clone().requires_grad_(), bases, consts).mask is False
    assert rust.accepts(q.double(), bases.double(), consts.double()).mask is None


# -- the Triton kernel (CUDA) -------------------------------------------------------------------


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("kind", ["none", "two", "grid", "degenerate"])
@pytest.mark.parametrize("n", [0, 1, 7, 127, 128, 129, 100_003, 2_000_001])
def test_triton_matches_the_reference(kind, n):
    project = steps.get("project")
    bases = _bases(kind, torch.float32)
    q, n_special = _q(n, bases)[0], len(SPECIAL)
    if n < 7:
        q, n_special = q[:n], 0
    q, bases, consts = q.cuda(), bases.cuda(), torch.tensor(CONSTS, device="cuda")
    ref = project.run("reference", q, bases, consts).xy
    out = project.run("triton", q, bases, consts).xy
    assert out.dtype == torch.float32 and out.shape == (len(q), 2) and out.device == q.device
    _check(ref, out, n_special, (kind, n), key="triton vs reference, float32")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_runs_through_the_plan_and_refuses_only_dtype_and_gradients():
    from probixi.steps.project import triton

    bases, consts = _bases("grid", device="cuda"), torch.tensor(CONSTS, device="cuda")
    q = _q(1000, bases.cpu())[0].cuda()
    steps.get("project")(q, bases, consts)
    assert "project/triton" in steps.counters()["calls"]
    assert triton.accepts(q.double(), bases, consts).mask is False
    assert triton.accepts(q, bases.double(), consts).mask is False
    assert triton.accepts(q.clone().requires_grad_(), bases, consts).mask is False
    assert triton.accepts(q[:0], bases, consts).mask is None


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_indexes_past_int32():
    # 3 N > 2**31 elements: the offsets need 64 bits. The step is elementwise
    # over reflections, so the reference on the tail alone checks the tail.
    n = 2**31 // 3 + 4099
    free, _ = torch.cuda.mem_get_info()
    if free < 24 * n:
        pytest.skip(f"needs {24 * n / 1e9:.0f} GB of GPU memory, {free / 1e9:.0f} GB free")
    bases, consts = _bases("grid", device="cuda"), torch.tensor(CONSTS, device="cuda")
    tail = _q(20_000, bases.cpu(), seed=9)[0].cuda()
    q = torch.zeros((n, 3), device="cuda")
    q[-len(tail):] = tail
    out = steps.get("project").run("triton", q, bases, consts).xy[-len(tail):].clone()
    del q
    ref = steps.get("project").run("reference", tail, bases, consts).xy
    _check(ref, out, len(SPECIAL), "past int32", key="triton vs reference, float32, past int32")


def test_zz_report_the_measured_errors():
    # last in the module: one line per comparison above (pytest -rP shows them)
    for key, worst in sorted(MEASURED.items()):
        print(f"project {key}: max error {worst:.3g} of the tolerance")
    assert all(w <= 1 for w in MEASURED.values())
