"""cell_check: the torch reference against the Triton (CUDA) and Rust (CPU)
kernels, on synthetic orientation matrices: crystals near and away from three
targets (right- and left-handed), arbitrary well-conditioned matrices,
singular and non-finite ones, and sizes from 0 to far beyond any old cap.

Tolerances are the step's (docs/design/step-backends.md §9): cell, B and U
Close (rtol 1e-4, atol 1e-4 x the field's RMS) on valid crystals; valid exact;
match exact except at a near-tie of the reference (a sorted edge or angle
within 1e-4 relative of a match boundary). Where the cell is invalid, B is the
identity and U = A; the cell of a singular A is unspecified.
"""

from __future__ import annotations

import math

import pytest
import torch

from probixi import steps
from probixi.steps import use_backends
from probixi.steps._capture import Close
from probixi.steps._native import has
from probixi.steps.cell_check import Params, targets

F64 = torch.float64
CUDA = torch.cuda.is_available()
WHY_NOT_NATIVE = has("cell_check_f32")
STEP = steps.get("cell_check")

TARGETS = {
    # bR-like (hexagonal), PAL-like (monoclinic) and a triclinic cell
    "hexagonal": (62.23, 62.23, 110.81, math.pi / 2, math.pi / 2, 2 * math.pi / 3),
    "monoclinic": (53.69, 216.89, 60.89, math.pi / 2, 2.0287, math.pi / 2),
    "triclinic": (40.0, 52.0, 71.0, 1.35, 1.75, 1.62),
}
PARAMS = {k: Params(t, 0.05, math.radians(3.0)) for k, t in TARGETS.items()}

BACKENDS = [
    pytest.param("triton", "cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", "cpu", marks=pytest.mark.skipif(WHY_NOT_NATIVE is not None, reason=str(WHY_NOT_NATIVE))),
]


# -- synthetic inputs ------------------------------------------------------------------------


def _rotations(n: int, g: torch.Generator) -> torch.Tensor:
    q = torch.randn(n, 4, generator=g, dtype=F64)
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def _crystals(n: int, target: tuple, seed: int = 0, spread: float = 0.03) -> torch.Tensor:
    """n orientation matrices A = R B(cell), float64, with the cell's edges and
    angles scattered about the target (about half within the match window);
    every 7th is left-handed (a negated column)."""
    g = torch.Generator().manual_seed(seed)
    t = torch.tensor(target, dtype=F64)
    a, b, c = (t[:3] * torch.exp(spread * torch.randn(n, 3, generator=g, dtype=F64))).unbind(-1)
    al, be, ga = (t[3:] + spread * torch.randn(n, 3, generator=g, dtype=F64)).unbind(-1)
    ca, cb, cg, sg = al.cos(), be.cos(), ga.cos(), ga.sin()
    cy = c * (ca - cb * cg) / sg
    cz = (c * c - (c * cb) ** 2 - cy * cy).sqrt()
    zero = torch.zeros_like(a)
    M = torch.stack(
        [torch.stack([a, b * cg, c * cb], -1), torch.stack([zero, b * sg, cy], -1), torch.stack([zero, zero, cz], -1)],
        -2,
    )
    assert torch.isfinite(M).all()
    A = _rotations(n, g) @ torch.linalg.inv(M).transpose(-1, -2)
    flip = torch.arange(n) % 7 == 3
    A[flip, :, 0] = -A[flip, :, 0]
    return A


def _arbitrary(n: int, seed: int = 1) -> torch.Tensor:
    """n random matrices of condition number below 30 (float64)."""
    g = torch.Generator().manual_seed(seed)
    A = 0.02 * torch.randn(4 * n + 16, 3, 3, generator=g, dtype=F64)
    A = A[torch.linalg.cond(A) < 30.0][:n]
    assert len(A) == n
    return A


NAN, INF = float("nan"), float("inf")
DEGENERATE = [
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # zero
    [[0.02, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.01]],  # a zero row
    [[0.02, 0.0, 0.01], [0.01, 0.0, 0.02], [0.03, 0.0, 0.01]],  # a zero column
    [[0.5, 0.25, 0.0], [0.5, 0.25, 0.0], [0.0, 0.0, 0.125]],  # equal rows (exact in binary)
    [[0.5, 0.25, 0.5], [0.25, 0.125, 0.25], [0.125, 0.5, 0.25]],  # a row half another
    [[NAN, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.01]],  # nan
    [[INF, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.01]],  # inf
]


def _mixed(target: tuple, n: int = 400, seed: int = 2) -> torch.Tensor:
    """Crystals, arbitrary and degenerate matrices interleaved in one call."""
    A = torch.cat([_crystals(n, target, seed), _arbitrary(n // 4, seed), torch.tensor(DEGENERATE, dtype=F64).repeat(5, 1, 1)])
    return A[torch.randperm(len(A), generator=torch.Generator().manual_seed(seed))]


# -- comparison ---------------------------------------------------------------------------------


def _near_boundary(cell: torch.Tensor, params: Params) -> torch.Tensor:
    # crystals with a sorted edge or angle within 1e-4 (relative) of a match boundary
    edges_t, angles_t = (torch.tensor(v, dtype=F64) for v in targets(params))
    e = cell[:, :3].sort(-1).values
    g = cell[:, 3:].sort(-1).values
    near_e = ((e - edges_t).abs() - params.edge_tolerance * edges_t).abs() <= 1e-4 * edges_t
    near_g = ((g - angles_t).abs() - params.angle_tolerance).abs() <= 1e-4 * angles_t
    return (near_e | near_g).any(-1)


def _agree(A: torch.Tensor, params: Params, ref, out) -> dict:
    """Assert the kernel's output ``out`` follows the reference's ``ref`` (both
    for A); returns the measured errors as fractions of the tolerance."""
    A = A.cpu()
    ref = type(ref)(*(x.cpu() for x in ref))
    out = type(out)(*(x.cpu() for x in out))
    n = A.shape[0]
    assert out.cell.shape == (n, 6) and out.cell.dtype == F64
    assert out.B.shape == out.U.shape == (n, 3, 3) and out.B.dtype == out.U.dtype == A.dtype
    assert out.valid.shape == out.match.shape == (n,)
    assert out.valid.dtype == out.match.dtype == torch.bool
    assert torch.equal(out.valid, ref.valid), (~(out.valid == ref.valid)).nonzero()
    v = ref.valid
    errors = {}
    for field in ("cell", "B", "U"):
        res = Close()(getattr(ref, field)[v], getattr(out, field)[v])
        assert res["failed"] == 0, (field, res)
        errors[field] = res["max_of_tol"]
    differ = ref.match != out.match
    assert not (differ & ~_near_boundary(ref.cell, params)).any(), differ.nonzero()
    errors["match_ties"] = int(differ.sum())
    bad = ~v
    if bad.any():
        eye = torch.eye(3, dtype=A.dtype).expand(int(bad.sum()), 3, 3)
        assert torch.equal(out.B[bad], eye) and torch.equal(ref.B[bad], eye)
        finite = bad & torch.isfinite(A).flatten(1).all(-1)
        assert torch.equal(out.U[finite], A[finite]) and torch.equal(ref.U[finite], A[finite])
    assert not out.match[bad].any()
    return errors


def _both(backend: str, device: str, A: torch.Tensor, params: Params):
    A = A.to(device)
    return STEP.run("reference", A, params), STEP.run(backend, A, params)


# -- the reference --------------------------------------------------------------------------


def test_reference_flags_singular_and_non_finite_matrices():
    for dtype in (torch.float32, F64):
        A = torch.tensor(DEGENERATE, dtype=dtype)
        out = STEP.run("reference", A, PARAMS["hexagonal"])
        assert not out.valid.any() and not out.match.any()
        assert torch.equal(out.B, torch.eye(3, dtype=dtype).expand(len(A), 3, 3))


def test_reference_takes_no_crystals_and_one():
    p = PARAMS["monoclinic"]
    empty = STEP.run("reference", torch.empty(0, 3, 3), p)
    assert empty.cell.shape == (0, 6) and empty.B.shape == (0, 3, 3) and empty.valid.shape == (0,)
    one = STEP.run("reference", _crystals(1, TARGETS["monoclinic"], spread=0.0).float(), p)
    assert one.valid.tolist() == [True] and one.match.tolist() == [True]
    torch.testing.assert_close(one.cell[0], torch.tensor(TARGETS["monoclinic"], dtype=F64), rtol=1e-5, atol=1e-5)


# -- the kernels against the reference ----------------------------------------------------------


@pytest.mark.parametrize("backend, device", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("target", sorted(TARGETS))
def test_kernel_matches_the_reference_on_crystals(backend, device, dtype, target):
    A = _crystals(5000, TARGETS[target], seed=7).to(dtype)
    ref, out = _both(backend, device, A, PARAMS[target])
    assert 0.2 < ref.match.float().mean() < 0.9 and ref.valid.all()
    errors = _agree(A, PARAMS[target], ref, out)
    print(backend, dtype, target, errors)


@pytest.mark.parametrize("backend, device", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_kernel_matches_the_reference_on_arbitrary_and_degenerate_matrices(backend, device, dtype):
    for target in sorted(TARGETS):
        A = _mixed(TARGETS[target]).to(dtype)
        ref, out = _both(backend, device, A, PARAMS[target])
        assert (~ref.valid).sum() == 5 * len(DEGENERATE)
        _agree(A, PARAMS[target], ref, out)
    A = _arbitrary(3000).to(dtype)
    ref, out = _both(backend, device, A, PARAMS["triclinic"])
    assert ref.valid.all()
    print(backend, dtype, "arbitrary", _agree(A, PARAMS["triclinic"], ref, out))


@pytest.mark.parametrize("backend, device", BACKENDS)
@pytest.mark.parametrize("n", [0, 1, 127, 128, 129, 1000])
def test_kernel_takes_every_small_size(backend, device, n):
    A = _mixed(TARGETS["hexagonal"])[:n].float()
    ref, out = _both(backend, device, A, PARAMS["hexagonal"])
    _agree(A, PARAMS["hexagonal"], ref, out)


@pytest.mark.parametrize("backend, device", BACKENDS)
def test_kernel_takes_sizes_far_beyond_any_cap(backend, device):
    # 300 000 crystals in one call: no size refuses, no chunk is lost
    A = _crystals(300_000, TARGETS["monoclinic"], seed=11).float()
    A[::1009] = 0.0  # singular ones scattered through the batch
    ref, out = _both(backend, device, A, PARAMS["monoclinic"])
    assert (~ref.valid).sum() == len(range(0, 300_000, 1009))
    _agree(A, PARAMS["monoclinic"], ref, out)


@pytest.mark.parametrize("backend, device", BACKENDS)
def test_kernel_takes_strided_inputs_and_leaves_them_alone(backend, device):
    A = _crystals(500, TARGETS["triclinic"], seed=3).float().to(device)
    strided = torch.stack([A, 2 * A], 1)[:, 0].transpose(-1, -2)  # neither row- nor column-contiguous
    before = strided.clone()
    out = STEP.run(backend, strided, PARAMS["triclinic"])
    assert torch.equal(strided, before)
    _agree(strided, PARAMS["triclinic"], STEP.run("reference", strided.contiguous(), PARAMS["triclinic"]), out)


@pytest.mark.parametrize("backend, device", BACKENDS)
def test_kernel_refuses_only_dtypes_and_gradients(backend, device):
    module = __import__(STEP.backends[backend], fromlist=["accepts"])
    p = PARAMS["hexagonal"]
    A = _crystals(10, TARGETS["hexagonal"]).float().to(device)
    assert module.accepts(A, p).mask is None
    assert module.accepts(A.double(), p).mask is None
    assert module.accepts(A[:1].expand(10**7, 3, 3), p).mask is None  # no size refuses
    assert module.accepts(A.half(), p).mask is False
    assert module.accepts(A.clone().requires_grad_(), p).mask is False


@pytest.mark.parametrize("backend, device", BACKENDS)
def test_the_step_runs_its_kernel_without_fallback(backend, device):
    A = _crystals(64, TARGETS["hexagonal"]).float().to(device)
    steps.reset_counters()
    with use_backends(fallback="error"):
        out = STEP(A, PARAMS["hexagonal"])
    assert f"cell_check/{backend}" in steps.counters()["calls"]
    _agree(A, PARAMS["hexagonal"], STEP.run("reference", A, PARAMS["hexagonal"]), out)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "reference"])
def test_no_host_sync_on_cuda(backend):
    A = _crystals(256, TARGETS["monoclinic"]).float().cuda()
    STEP.run(backend, A, PARAMS["monoclinic"])  # compile and warm up first
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        STEP.run(backend, A, PARAMS["monoclinic"])
    finally:
        torch.cuda.set_sync_debug_mode("default")
