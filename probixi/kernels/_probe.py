import torch
import triton
import triton.language as tl


@triton.jit
def _add_one(X, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(X + i, tl.load(X + i, i < N) + 1.0, i < N)


def add_one(x: torch.Tensor) -> torch.Tensor:
    # the environment probe: compiles and runs one trivial kernel
    y = x.clone()
    _add_one[(1,)](y, y.numel(), BLOCK=triton.next_power_of_2(max(y.numel(), 16)))
    return y
