"""Recover image intensities from fixed-triangulation mesh areas."""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

ClampValue = Optional[Union[bool, tuple[float, float]]]


def _as_batched_grid(grid: torch.Tensor, name: str) -> tuple[torch.Tensor, bool]:
    if not isinstance(grid, torch.Tensor):
        raise TypeError(f"{name} must be a torch tensor")
    unbatched = grid.ndim == 3
    if unbatched:
        grid = grid.unsqueeze(0)
    if grid.ndim != 4 or grid.shape[1] != 2:
        raise ValueError(f"{name} must have shape (2,H,W) or (B,2,H,W)")
    if grid.shape[-2] < 2 or grid.shape[-1] < 2:
        raise ValueError(f"{name} height and width must be at least 2")
    if not torch.is_floating_point(grid) or not torch.isfinite(grid).all():
        raise ValueError(f"{name} must contain finite floating-point coordinates")
    return grid, unbatched


def _triangle_areas(grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p00 = grid[:, :, :-1, :-1]
    p10 = grid[:, :, :-1, 1:]
    p01 = grid[:, :, 1:, :-1]
    p11 = grid[:, :, 1:, 1:]

    def area(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        first, second = b - a, c - a
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        return cross.abs() * 0.5

    return area(p00, p10, p01), area(p11, p01, p10)


def _dual_areas(grid: torch.Tensor) -> torch.Tensor:
    batch, _, height, width = grid.shape
    triangle_1, triangle_2 = _triangle_areas(grid)
    dual = torch.zeros(
        (batch, height, width), dtype=grid.dtype, device=grid.device
    )
    contribution_1 = triangle_1 / 3.0
    contribution_2 = triangle_2 / 3.0
    dual[:, :-1, :-1] += contribution_1
    dual[:, :-1, 1:] += contribution_1
    dual[:, 1:, :-1] += contribution_1
    dual[:, 1:, 1:] += contribution_2
    dual[:, 1:, :-1] += contribution_2
    dual[:, :-1, 1:] += contribution_2
    return dual


def _geometric_vertex_weights(
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Boundary weights used by the GIR/C++ target mass discretization."""
    weights = torch.ones((height, width), dtype=dtype, device=device)
    weights[0, 0] = 6.0
    weights[-1, -1] = 6.0
    weights[0, -1] = 3.0
    weights[-1, 0] = 3.0
    if width > 2:
        weights[0, 1:-1] = 2.0
        weights[-1, 1:-1] = 2.0
    if height > 2:
        weights[1:-1, 0] = 2.0
        weights[1:-1, -1] = 2.0
    return weights


def _broadcast_parameter(
    value: Union[float, torch.Tensor],
    shape: tuple[int, ...],
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    if tensor.numel() == 1:
        return tensor.reshape((1,) * len(shape)).expand(shape)
    if tuple(tensor.shape) == shape:
        return tensor
    if tensor.numel() == math.prod(shape):
        return tensor.reshape(shape)
    raise ValueError(f"{name} must be scalar or have shape {shape}, got {tuple(tensor.shape)}")


def _clamp_output(image: torch.Tensor, clamp: ClampValue) -> torch.Tensor:
    if clamp is None or clamp is False:
        return image
    limits = (0.0, 1.0) if clamp is True else clamp
    if not isinstance(limits, tuple) or len(limits) != 2:
        raise ValueError("clamp must be None, a bool, or a (minimum, maximum) tuple")
    lower, upper = map(float, limits)
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
        raise ValueError("clamp limits must be finite and ordered")
    return image.clamp(lower, upper)


def recover_grayscale_from_mesh_batch(
    src_grid: torch.Tensor,
    tgt_grid: torch.Tensor,
    channel_mean: Union[float, torch.Tensor],
    offset: Union[float, torch.Tensor] = 0.0,
    clamp: ClampValue = None,
) -> torch.Tensor:
    """Recover one channel using GIR ``G=sum(I)`` weighted vertex areas.

    ``channel_mean`` is converted to ``G_I=channel_mean*H*W``. Recovery then
    distributes ``G_I + offset*H*W`` over the target mesh's barycentric
    dual areas multiplied by the GIR/C++ boundary weights, and finally
    subtracts ``offset``. For a regular identity grid this returns the
    constant ``channel_mean`` image.
    """
    src_grid, src_unbatched = _as_batched_grid(src_grid, "src_grid")
    tgt_grid, tgt_unbatched = _as_batched_grid(tgt_grid, "tgt_grid")
    if src_grid.shape != tgt_grid.shape:
        raise ValueError("src_grid and tgt_grid must have identical shapes")
    if src_unbatched != tgt_unbatched:
        raise ValueError("src_grid and tgt_grid must both be batched or unbatched")
    if src_grid.device != tgt_grid.device or src_grid.dtype != tgt_grid.dtype:
        raise ValueError("src_grid and tgt_grid must share device and dtype")

    batch = src_grid.shape[0]
    means = _broadcast_parameter(
        channel_mean,
        (batch,),
        name="channel_mean",
        device=src_grid.device,
        dtype=src_grid.dtype,
    )
    offsets = _broadcast_parameter(
        offset,
        (batch,),
        name="offset",
        device=src_grid.device,
        dtype=src_grid.dtype,
    )
    if torch.any(means < 0):
        raise ValueError("channel_mean must be non-negative")
    if torch.any(offsets < 0):
        raise ValueError("offset must be non-negative")

    _, _, height, width = tgt_grid.shape
    tgt_dual = _dual_areas(tgt_grid)
    weights = _geometric_vertex_weights(
        height,
        width,
        device=tgt_grid.device,
        dtype=tgt_grid.dtype,
    )
    weighted_area = tgt_dual * weights
    area_mean = weighted_area.mean(dim=(-2, -1), keepdim=True)
    threshold = torch.finfo(weighted_area.dtype).tiny
    if torch.any(area_mean <= threshold) or not torch.isfinite(weighted_area).all():
        raise ValueError("target grid has invalid or degenerate weighted area")
    normalized_measure = weighted_area / area_mean
    image = (
        normalized_measure * (means + offsets)[:, None, None]
        - offsets[:, None, None]
    )
    image = _clamp_output(image, clamp)
    if not torch.isfinite(image).all():
        raise RuntimeError("mesh recovery produced non-finite image values")
    return image.squeeze(0) if src_unbatched else image


def recover_rgb_from_mesh_batch(
    src_grid_rgb: torch.Tensor,
    tgt_grid_rgb: torch.Tensor,
    channel_means: torch.Tensor,
    offset: Union[float, torch.Tensor] = 0.0,
    clamp: ClampValue = None,
) -> torch.Tensor:
    """Recover RGB from per-channel meshes shaped ``(B,3,2,H,W)``.

    A common source or target grid shaped ``(B,2,H,W)`` is also accepted and
    broadcast across the three channels.
    """
    if not isinstance(src_grid_rgb, torch.Tensor) or not isinstance(
        tgt_grid_rgb, torch.Tensor
    ):
        raise TypeError("RGB grids must be torch tensors")

    def expand_rgb_grid(grid: torch.Tensor, name: str) -> torch.Tensor:
        if grid.ndim == 4 and grid.shape[1] == 2:
            return grid[:, None].expand(-1, 3, -1, -1, -1)
        if grid.ndim == 5 and grid.shape[1:3] == (3, 2):
            return grid
        raise ValueError(f"{name} must have shape (B,2,H,W) or (B,3,2,H,W)")

    src = expand_rgb_grid(src_grid_rgb, "src_grid_rgb")
    tgt = expand_rgb_grid(tgt_grid_rgb, "tgt_grid_rgb")
    if src.shape != tgt.shape:
        raise ValueError("source and target RGB grids must have matching shapes")
    if src.device != tgt.device or src.dtype != tgt.dtype:
        raise ValueError("source and target RGB grids must share device and dtype")
    if not torch.isfinite(src).all() or not torch.isfinite(tgt).all():
        raise ValueError("RGB grids must be finite")

    batch, _, _, height, width = src.shape
    means = _broadcast_parameter(
        channel_means,
        (batch, 3),
        name="channel_means",
        device=src.device,
        dtype=src.dtype,
    )
    offsets = _broadcast_parameter(
        offset,
        (batch, 3),
        name="offset",
        device=src.device,
        dtype=src.dtype,
    )
    recovered = recover_grayscale_from_mesh_batch(
        src.reshape(batch * 3, 2, height, width),
        tgt.reshape(batch * 3, 2, height, width),
        means.reshape(-1),
        offsets.reshape(-1),
        clamp=clamp,
    )
    output = recovered.reshape(batch, 3, height, width)
    if not torch.isfinite(output).all():
        raise RuntimeError("RGB mesh recovery produced non-finite values")
    return output
