from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

# Upper clip, in sigma, on residuals entering the local-background annulus
LOCAL_BG_CLIP_K = 5.0


def gaussian_kernel_2d(
    size: int,
    sigma: float,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    if size < 1 or size % 2 != 1:
        raise ValueError("size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    ax = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2.0
    g1 = torch.exp(-0.5 * (ax / sigma) ** 2)
    k = g1.view(-1, 1) * g1.view(1, -1)
    return k / k.sum()


def _separable_1d(kernel: Tensor) -> Tensor:
    # 1D factor of a separable kernel K = outer(a, a): a = K[:, c] / sqrt(K[c, c])
    c = kernel.shape[0] // 2
    center = kernel[c, c].clamp_min(1e-30)
    return kernel[:, c] / center.sqrt()


def _sep_correlate(x4d: Tensor, a: Tensor, pad_mode: str = "constant") -> Tensor:
    # correlate (N,1,H,W) with outer(a, a) as two 1D convs (rows then cols)
    k = int(a.numel())
    p = k // 2
    kr = a.view(1, 1, k, 1)
    kc = a.view(1, 1, 1, k)
    if pad_mode == "constant":
        xr = F.pad(x4d, (0, 0, p, p))
        t = F.conv2d(xr, kr)
        tc = F.pad(t, (p, p, 0, 0))
    else:
        xr = F.pad(x4d, (0, 0, p, p), mode=pad_mode)
        t = F.conv2d(xr, kr)
        tc = F.pad(t, (p, p, 0, 0), mode=pad_mode)
    return F.conv2d(tc, kc)


_BOX_KERNEL_CACHE: dict = {}


def _box_kernels(radius: int, device: torch.device, dtype):
    key = (radius, device, dtype)
    got = _BOX_KERNEL_CACHE.get(key)
    if got is None:
        k = 2 * radius + 1
        kr = torch.ones(1, 1, k, 1, device=device, dtype=dtype)
        kc = torch.ones(1, 1, 1, k, device=device, dtype=dtype)
        got = (kr, kc)
        _BOX_KERNEL_CACHE[key] = got
    return got


@torch.no_grad()
def _box_sum(x: Tensor, radius: int) -> Tensor:
    # (2r+1)^2 box sum with zero-pad edges, as two 1D ones-convolutions
    if radius < 1:
        return x.clone()
    xb = x.view(1, 1, *x.shape) if x.ndim == 2 else x.unsqueeze(1)
    kr, kc = _box_kernels(radius, x.device, x.dtype)
    t = F.conv2d(F.pad(xb, (0, 0, radius, radius)), kr)
    t = F.conv2d(F.pad(t, (radius, radius, 0, 0)), kc)
    return t.reshape(x.shape)


@torch.no_grad()
def annulus_count(
    mask: Tensor, inner_radius: int, outer_radius: int, dtype: torch.dtype
) -> Tensor:
    # per-pixel valid-pixel count over the (outer minus inner) box annulus:
    # the step mask_constants (probixi/steps/mask_constants), in the old signature
    from ...steps.mask_constants import STEP, Params, dtype_name

    params = Params((inner_radius, outer_radius), dtype_name(dtype))
    return STEP(mask, None, (), params).count


@torch.no_grad()
def local_mean_var(
    residual: Tensor,
    mask: Tensor,
    inner_radius: int,
    outer_radius: int,
    count: Optional[Tensor] = None,
    clip_hi: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    # Masked mean, var of min(residual, clip_hi) over inner < |offset|_inf <= outer:
    # the local_mean_var step (probixi/steps/local_mean_var), in the old signature
    from ...steps.local_mean_var import STEP, Params

    out = STEP(residual, mask, count, clip_hi, Params(inner_radius, outer_radius))
    return out.mean, out.var


@torch.no_grad()
def matched_filter_z(
    z: Tensor,
    kernel: Tensor,
    mask: Tensor,
    den: Optional[Tensor] = None,
    zm: Optional[Tensor] = None,
) -> Tensor:
    # The step probixi.steps.matched_filter, (H, W) or (B, H, W). zm, once a
    # precomputed z * mask, is accepted for the old signature and not needed.
    from ...steps.matched_filter import STEP, Params

    if den is None:
        # den = sum(u^2 m): unit variance under H0 however much of u is masked
        u = (kernel / kernel.norm().clamp_min(1e-12)).to(z)
        kH, kW = u.shape
        pad = (kW // 2, kW // 2, kH // 2, kH // 2)
        m = mask.to(z).view(1, 1, *mask.shape)
        den = F.conv2d(F.pad(m, pad), (u * u).view(1, 1, kH, kW)).reshape(mask.shape)
    return STEP(z, kernel, mask, den, Params()).T


@torch.no_grad()
def matched_filter_z_stack(
    z: Tensor, kernel: Tensor, mask: Tensor, den: Optional[Tensor] = None
) -> Tensor:
    # matched_filter_z of a (B, H, W) stack as two depthwise (grouped) 1D
    # convolutions, the frames as channels: 5-9x faster on a GPU than a
    # single-channel convolution per frame
    u = (kernel / kernel.norm().clamp_min(1e-12)).to(z)
    uhat = _separable_1d(u)
    n = uhat.numel()
    B, H, W = z.shape
    zm = (z * mask.to(z)).view(1, B, H, W)
    rows = uhat.view(1, 1, 1, n).expand(B, 1, 1, n).contiguous()
    cols = uhat.view(1, 1, n, 1).expand(B, 1, n, 1).contiguous()
    num = F.conv2d(zm, rows, padding=(0, n // 2), groups=B)
    num = F.conv2d(num, cols, padding=(n // 2, 0), groups=B).view(B, H, W)
    if den is None:
        den = matched_filter_denominator(mask, kernel)
    return num / den.clamp_min(1e-12).sqrt()


@torch.no_grad()
def matched_filter_denominator(mask: Tensor, kernel: Tensor) -> Tensor:
    # Per-pixel valid kernel energy sum(u^2 * mask): the step mask_constants
    from ...steps.mask_constants import STEP, Params, dtype_name

    return STEP(mask, None, (kernel,), Params(None, dtype_name(kernel.dtype))).mf_den[0]


@torch.no_grad()
def mask_denominator(mask: Tensor, kernel: Tensor) -> Tensor:
    # Per-pixel kernel weight on valid pixels, the normaliser of smooth_logits:
    # the step mask_constants
    from ...steps.mask_constants import STEP, Params, dtype_name

    if kernel.ndim != 2:
        raise ValueError("kernel must be 2D")
    return STEP(mask, kernel, (), Params(None, dtype_name(kernel.dtype))).smooth_den


@torch.no_grad()
def smooth_logits(
    logits: Tensor,
    kernel: Tensor,
    mask: Optional[Tensor] = None,
    den: Optional[Tensor] = None,
) -> Tensor:
    # Mask-weighted local average of one (H, W) frame: the step
    # probixi.steps.smooth_logits (K separable, reflect-padded)
    if logits.ndim != 2 or kernel.ndim != 2:
        raise ValueError("logits and kernel must be 2D")
    return _smooth_logits_step(logits, kernel, mask, den)


@torch.no_grad()
def smooth_logits_batch(
    logits: Tensor,
    kernel: Tensor,
    mask: Optional[Tensor] = None,
    den: Optional[Tensor] = None,
) -> Tensor:
    # Batched smooth_logits; logits (B,H,W), mask and den (H,W) shared by the batch
    if logits.ndim != 3 or kernel.ndim != 2:
        raise ValueError("logits must be 3D (B,H,W) and kernel must be 2D")
    return _smooth_logits_step(logits, kernel, mask, den)


def _smooth_logits_step(
    logits: Tensor, kernel: Tensor, mask: Optional[Tensor], den: Optional[Tensor]
) -> Tensor:
    from ...steps.smooth_logits import STEP

    if mask is not None and den is None:
        den = mask_denominator(mask, kernel)
    return STEP(logits, kernel, mask, den).smoothed
