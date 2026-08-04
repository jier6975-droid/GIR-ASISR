"""Batched grid and Beltrami-coefficient utilities."""

from __future__ import annotations

import math
from typing import Union

import torch


def create_reference_grid(
    batch_size: int,
    height: int,
    width: int,
    grid_range: tuple[float, float] = (-5.0, 5.0),
    device: Union[torch.device, str, None] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create ``(B,2,H,W)`` coordinates with x left-to-right and y top-to-bottom."""
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(height, int) or height < 2:
        raise ValueError("height must be an integer greater than or equal to 2")
    if not isinstance(width, int) or width < 2:
        raise ValueError("width must be an integer greater than or equal to 2")
    if len(grid_range) != 2:
        raise ValueError("grid_range must contain exactly (minimum, maximum)")
    lower, upper = map(float, grid_range)
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("grid_range must be finite and strictly increasing")
    if not dtype.is_floating_point:
        raise TypeError("reference-grid dtype must be floating point")

    x = torch.linspace(lower, upper, width, device=device, dtype=dtype)
    y = torch.linspace(upper, lower, height, device=device, dtype=dtype)
    grid_x = x.view(1, 1, width).expand(batch_size, height, width)
    grid_y = y.view(1, height, 1).expand(batch_size, height, width)
    return torch.stack((grid_x, grid_y), dim=1)


def _validate_grid_pair(
    src_grid: torch.Tensor,
    tgt_grid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    if not isinstance(src_grid, torch.Tensor) or not isinstance(tgt_grid, torch.Tensor):
        raise TypeError("src_grid and tgt_grid must be torch tensors")
    squeeze_batch = src_grid.ndim == 3
    if squeeze_batch:
        src_grid = src_grid.unsqueeze(0)
        tgt_grid = tgt_grid.unsqueeze(0)
    if (
        src_grid.ndim != 4
        or tgt_grid.ndim != 4
        or src_grid.shape != tgt_grid.shape
        or src_grid.shape[1] != 2
    ):
        raise ValueError(
            "src_grid and tgt_grid must have equal (2,H,W) or (B,2,H,W) shapes"
        )
    if src_grid.shape[-2] < 2 or src_grid.shape[-1] < 2:
        raise ValueError("grid height and width must be at least 2")
    if src_grid.device != tgt_grid.device:
        raise ValueError("src_grid and tgt_grid must be on the same device")
    if not torch.is_floating_point(src_grid) or not torch.is_floating_point(tgt_grid):
        raise TypeError("grid coordinates must be floating point")
    if src_grid.dtype != tgt_grid.dtype:
        raise ValueError("src_grid and tgt_grid must have the same dtype")
    if not torch.isfinite(src_grid).all() or not torch.isfinite(tgt_grid).all():
        raise ValueError("grid coordinates must be finite")
    return src_grid, tgt_grid, squeeze_batch


def compute_face_beltrami(
    src_grid: torch.Tensor,
    tgt_grid: torch.Tensor,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    """Compute complex μ on both fixed triangles of every rectangular-grid cell."""
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    src_grid, tgt_grid, squeeze_batch = _validate_grid_pair(src_grid, tgt_grid)
    if src_grid.dtype not in (torch.float32, torch.float64):
        src_grid = src_grid.float()
        tgt_grid = tgt_grid.float()

    src_00 = src_grid[:, :, :-1, :-1]
    src_10 = src_grid[:, :, :-1, 1:]
    src_01 = src_grid[:, :, 1:, :-1]
    src_11 = src_grid[:, :, 1:, 1:]
    tgt_00 = tgt_grid[:, :, :-1, :-1]
    tgt_10 = tgt_grid[:, :, :-1, 1:]
    tgt_01 = tgt_grid[:, :, 1:, :-1]
    tgt_11 = tgt_grid[:, :, 1:, 1:]

    # T1=(00,10,01), T2=(11,01,10).
    z1 = torch.stack((src_00, src_11), dim=1)
    z2 = torch.stack((src_10, src_01), dim=1)
    z3 = torch.stack((src_01, src_10), dim=1)
    w1 = torch.stack((tgt_00, tgt_11), dim=1)
    w2 = torch.stack((tgt_10, tgt_01), dim=1)
    w3 = torch.stack((tgt_01, tgt_10), dim=1)

    z21 = z2 - z1
    z32 = z3 - z2
    z13 = z1 - z3
    z1x, z1y = z1[:, :, 0], z1[:, :, 1]
    z2x, z2y = z2[:, :, 0], z2[:, :, 1]
    z3x, z3y = z3[:, :, 0], z3[:, :, 1]
    signed_double_area = (
        z1x * z2y
        - z1y * z2x
        + z2x * z3y
        - z2y * z3x
        + z3x * z1y
        - z3y * z1x
    )
    if torch.any(signed_double_area.abs() <= epsilon):
        raise ValueError("source grid contains a degenerate triangle")

    w1x, w1y = w1[:, :, 0], w1[:, :, 1]
    w2x, w2y = w2[:, :, 0], w2[:, :, 1]
    w3x, w3y = w3[:, :, 0], w3[:, :, 1]
    z21x, z21y = z21[:, :, 0], z21[:, :, 1]
    z32x, z32y = z32[:, :, 0], z32[:, :, 1]
    z13x, z13y = z13[:, :, 0], z13[:, :, 1]

    u_x = (-z32y * w1x - z13y * w2x - z21y * w3x) / signed_double_area
    u_y = (z32x * w1x + z13x * w2x + z21x * w3x) / signed_double_area
    v_x = (-z32y * w1y - z13y * w2y - z21y * w3y) / signed_double_area
    v_y = (z32x * w1y + z13x * w2y + z21x * w3y) / signed_double_area

    f_z_bar = torch.complex((u_x - v_y) * 0.5, (v_x + u_y) * 0.5)
    f_z = torch.complex((u_x + v_y) * 0.5, (v_x - u_y) * 0.5)
    safe_f_z = torch.where(
        f_z.abs() > epsilon,
        f_z,
        torch.complex(torch.full_like(f_z.real, epsilon), torch.zeros_like(f_z.real)),
    )
    mu = f_z_bar / safe_f_z
    if not torch.isfinite(mu).all():
        raise RuntimeError("Beltrami computation produced non-finite values")
    return mu.squeeze(0) if squeeze_batch else mu


def compute_vertex_beltrami(
    src_grid: torch.Tensor,
    tgt_grid: torch.Tensor,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    """Average fixed-triangulation face μ values onto grid vertices."""
    src_grid, tgt_grid, squeeze_batch = _validate_grid_pair(src_grid, tgt_grid)
    batch, _, height, width = src_grid.shape
    face_mu = compute_face_beltrami(src_grid, tgt_grid, epsilon)
    vertex_sum = torch.zeros(
        (batch, height, width), dtype=face_mu.dtype, device=face_mu.device
    )
    vertex_count = torch.zeros(
        (batch, height, width), dtype=face_mu.real.dtype, device=face_mu.device
    )
    ones = torch.ones(
        (batch, height - 1, width - 1),
        dtype=vertex_count.dtype,
        device=vertex_count.device,
    )
    triangle_1, triangle_2 = face_mu[:, 0], face_mu[:, 1]

    vertex_sum[:, :-1, :-1] += triangle_1
    vertex_sum[:, :-1, 1:] += triangle_1
    vertex_sum[:, 1:, :-1] += triangle_1
    vertex_count[:, :-1, :-1] += ones
    vertex_count[:, :-1, 1:] += ones
    vertex_count[:, 1:, :-1] += ones

    vertex_sum[:, 1:, 1:] += triangle_2
    vertex_sum[:, 1:, :-1] += triangle_2
    vertex_sum[:, :-1, 1:] += triangle_2
    vertex_count[:, 1:, 1:] += ones
    vertex_count[:, 1:, :-1] += ones
    vertex_count[:, :-1, 1:] += ones

    vertex_mu = vertex_sum / vertex_count
    if not torch.isfinite(vertex_mu).all():
        raise RuntimeError("face-to-vertex aggregation produced non-finite values")
    return vertex_mu.squeeze(0) if squeeze_batch else vertex_mu


def complex_to_channels(mu: torch.Tensor) -> torch.Tensor:
    """Interleave complex channels as ``[c0.re,c0.im,c1.re,c1.im,...]``."""
    if not isinstance(mu, torch.Tensor) or not torch.is_complex(mu):
        raise TypeError("mu must be a complex torch tensor")
    if mu.ndim == 2:
        return torch.stack((mu.real, mu.imag), dim=0)
    if mu.ndim not in (3, 4):
        raise ValueError("complex mu must have shape (H,W), (C,H,W), or (B,C,H,W)")
    channels = mu.shape[-3]
    output_shape = (*mu.shape[:-3], channels * 2, *mu.shape[-2:])
    return torch.stack((mu.real, mu.imag), dim=-3).reshape(output_shape)


def channels_to_complex(channels: torch.Tensor) -> torch.Tensor:
    """Convert interleaved real-imaginary channels back to a complex tensor."""
    if not isinstance(channels, torch.Tensor):
        raise TypeError("channels must be a torch tensor")
    if torch.is_complex(channels) or not torch.is_floating_point(channels):
        raise TypeError("channels must be a real floating-point tensor")
    if channels.ndim not in (3, 4):
        raise ValueError("channels must have shape (2C,H,W) or (B,2C,H,W)")
    count = channels.shape[-3]
    if count < 2 or count % 2:
        raise ValueError("real-imaginary channel count must be a positive even number")
    paired = channels.reshape(*channels.shape[:-3], count // 2, 2, *channels.shape[-2:])
    result = torch.complex(paired[..., 0, :, :], paired[..., 1, :, :])
    return result.squeeze(-3) if count == 2 else result


def project_mu(mu: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Radially project complex or interleaved μ to satisfy ``|μ| <= 1-eps``."""
    if not isinstance(mu, torch.Tensor):
        raise TypeError("mu must be a torch tensor")
    if not math.isfinite(float(eps)) or not 0 < eps < 1:
        raise ValueError("eps must be finite and lie strictly between 0 and 1")
    if not torch.isfinite(mu).all():
        raise ValueError("mu contains non-finite values")

    if torch.is_complex(mu):
        magnitude = mu.abs()
        scale = torch.where(
            magnitude > 1.0 - eps,
            (1.0 - eps) / magnitude.clamp_min(torch.finfo(magnitude.dtype).tiny),
            torch.ones_like(magnitude),
        )
        return mu * scale

    if not torch.is_floating_point(mu) or mu.ndim not in (3, 4):
        raise TypeError("real mu must be floating point with interleaved channels")
    complex_mu = channels_to_complex(mu)
    projected = project_mu(complex_mu, eps=eps)
    return complex_to_channels(projected)
