"""High-level RGB GIR encoder and non-differentiable decoder."""

from __future__ import annotations

from collections.abc import Mapping
import math
import os
from typing import Any, Optional, Union

import torch
from torch import nn

from .beltrami import (
    complex_to_channels,
    compute_vertex_beltrami,
    create_reference_grid,
    project_mu,
)
from .fno import load_fno_checkpoint
from .measure import to_target_measure
from .recovery import ClampValue, recover_rgb_from_mesh_batch
from .solver import solve_rgb_meshes_from_mu6


class GIRCodec(nn.Module):
    """Encode RGB as six μ channels and decode μ through mesh recovery."""

    def __init__(
        self,
        fno: Optional[nn.Module] = None,
        checkpoint: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        fno_params: Optional[Mapping[str, int]] = None,
        map_location: Any = "cpu",
        freeze_fno: bool = True,
        measure_eps: float = 1e-6,
        grid_range: tuple[float, float] = (-5.0, 5.0),
        predict_mode: str = "absolute",
        projection_eps: float = 1e-6,
        solver_boundary: str = "square",
    ) -> None:
        """Initialize from an FNO module or a checkpoint plus optional parameters."""
        super().__init__()
        if (fno is None) == (checkpoint is None):
            raise ValueError("provide exactly one of fno or checkpoint")
        if checkpoint is not None:
            loaded = load_fno_checkpoint(checkpoint, map_location=map_location)
            if fno_params is not None:
                required = {"modes1", "modes2", "width"}
                missing = required.difference(fno_params)
                if missing:
                    raise ValueError(f"fno_params is missing keys: {sorted(missing)}")
                actual = {
                    "modes1": loaded.modes1,
                    "modes2": loaded.modes2,
                    "width": loaded.width,
                }
                expected = {key: int(fno_params[key]) for key in required}
                if expected != actual:
                    raise ValueError(
                        f"fno_params {expected} disagree with checkpoint {actual}"
                    )
            fno = loaded
        if not isinstance(fno, nn.Module):
            raise TypeError("fno must be a torch.nn.Module")
        if not math.isfinite(float(measure_eps)) or measure_eps < 0:
            raise ValueError("measure_eps must be finite and non-negative")
        if len(grid_range) != 2:
            raise ValueError("grid_range must contain exactly (minimum, maximum)")
        lower, upper = map(float, grid_range)
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError("grid_range must be finite and strictly increasing")
        if predict_mode not in {"absolute", "offset"}:
            raise ValueError("predict_mode must be 'absolute' or 'offset'")
        if not math.isfinite(float(projection_eps)) or not 0 < projection_eps < 1:
            raise ValueError("projection_eps must lie strictly between 0 and 1")
        if solver_boundary not in {"square", "identity"}:
            raise ValueError("solver_boundary must be 'square' or 'identity'")

        self.fno = fno
        self.freeze_fno = bool(freeze_fno)
        self.measure_eps = float(measure_eps)
        self.grid_range = (lower, upper)
        self.predict_mode = predict_mode
        self.projection_eps = float(projection_eps)
        self.solver_boundary = solver_boundary
        if self.freeze_fno:
            self.fno.requires_grad_(False)
            self.fno.eval()

    def train(self, mode: bool = True) -> "GIRCodec":
        """Set module mode while keeping a frozen FNO in evaluation mode."""
        super().train(mode)
        if self.freeze_fno:
            self.fno.eval()
        return self

    def encode_rgb(
        self,
        rgb: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encode ``(B,3,H,W)`` RGB values in ``[0,1]`` as ``(B,6,H,W)`` μ."""
        if (
            not isinstance(rgb, torch.Tensor)
            or rgb.ndim != 4
            or rgb.shape[1] != 3
            or not torch.is_floating_point(rgb)
        ):
            raise ValueError("rgb must be a floating tensor of shape (B,3,H,W)")
        if rgb.shape[-2] < 2 or rgb.shape[-1] < 2:
            raise ValueError("RGB height and width must be at least 2")
        if not torch.isfinite(rgb).all():
            raise ValueError("rgb contains non-finite values")
        if torch.any(rgb < 0) or torch.any(rgb > 1):
            raise ValueError("rgb values must lie in [0,1]")

        batch, _, height, width = rgb.shape
        flattened = rgb.reshape(batch * 3, 1, height, width)
        measure, means = to_target_measure(flattened, eps=self.measure_eps)
        meshes = self.fno(measure.permute(0, 2, 3, 1))
        if not isinstance(meshes, torch.Tensor) or meshes.shape != (
            batch * 3,
            2,
            height,
            width,
        ):
            actual = tuple(meshes.shape) if isinstance(meshes, torch.Tensor) else type(meshes)
            raise RuntimeError(
                "FNO must return shape "
                f"{(batch * 3, 2, height, width)}, got {actual}"
            )
        if not torch.is_floating_point(meshes) or not torch.isfinite(meshes).all():
            raise RuntimeError("FNO returned invalid mesh coordinates")

        if self.predict_mode == "offset":
            fno_reference = create_reference_grid(
                batch * 3,
                height,
                width,
                grid_range=(0.0, 1.0),
                device=meshes.device,
                dtype=meshes.dtype,
            )
            meshes = meshes + fno_reference

        reference_flat = create_reference_grid(
            batch * 3,
            height,
            width,
            grid_range=self.grid_range,
            device=meshes.device,
            dtype=meshes.dtype,
        )
        complex_mu = compute_vertex_beltrami(reference_flat, meshes)
        complex_rgb = complex_mu.reshape(batch, 3, height, width)
        mu6 = complex_to_channels(complex_rgb)
        if mu6.shape != (batch, 6, height, width) or not torch.isfinite(mu6).all():
            raise RuntimeError("GIR encoding produced invalid mu6")

        reference_grid = reference_flat.reshape(batch, 3, 2, height, width)[:, 0]
        metadata: dict[str, Any] = {
            "channel_means": means.reshape(batch, 3),
            "meshes": meshes.reshape(batch, 3, 2, height, width),
            "reference_grid": reference_grid,
            "grid_range": self.grid_range,
            "offset": self.measure_eps,
        }
        return mu6, metadata

    def decode_mu(
        self,
        mu6: torch.Tensor,
        metadata: Optional[Mapping[str, Any]] = None,
        *,
        channel_means: Optional[torch.Tensor] = None,
        grid_range: Optional[tuple[float, float]] = None,
        offset: Optional[Union[float, torch.Tensor]] = None,
        clamp: ClampValue = (0.0, 1.0),
        project: bool = True,
        return_mesh: bool = False,
    ) -> Union[torch.Tensor, dict[str, torch.Tensor]]:
        """Decode ``(B,6,H,W)`` μ through SciPy solve and RGB mesh recovery."""
        if (
            not isinstance(mu6, torch.Tensor)
            or mu6.ndim != 4
            or mu6.shape[1] != 6
            or not torch.is_floating_point(mu6)
            or torch.is_complex(mu6)
        ):
            raise ValueError("mu6 must be a real floating tensor of shape (B,6,H,W)")
        if not torch.isfinite(mu6).all():
            raise ValueError("mu6 contains non-finite values")
        if not isinstance(return_mesh, bool):
            raise TypeError("return_mesh must be a bool")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping or None")

        if channel_means is None and metadata is not None:
            value = metadata.get("channel_means")
            if isinstance(value, torch.Tensor):
                channel_means = value
        if channel_means is None:
            raise ValueError("channel_means must be supplied directly or in metadata")

        selected_range = grid_range
        if selected_range is None and metadata is not None:
            metadata_range = metadata.get("grid_range")
            if isinstance(metadata_range, (tuple, list)) and len(metadata_range) == 2:
                selected_range = (float(metadata_range[0]), float(metadata_range[1]))
        if selected_range is None:
            selected_range = self.grid_range

        selected_offset: Union[float, torch.Tensor]
        if offset is not None:
            selected_offset = offset
        elif metadata is not None and "offset" in metadata:
            selected_offset = metadata["offset"]
        else:
            selected_offset = self.measure_eps

        safe_mu6 = (
            project_mu(mu6, eps=self.projection_eps) if project else mu6
        )
        meshes = solve_rgb_meshes_from_mu6(
            safe_mu6,
            grid_range=selected_range,
            boundary=self.solver_boundary,
            project=False,
            eps=self.projection_eps,
        )
        batch, _, height, width = (
            mu6.shape[0],
            mu6.shape[1],
            mu6.shape[2],
            mu6.shape[3],
        )
        reference = create_reference_grid(
            batch,
            height,
            width,
            grid_range=selected_range,
            device=meshes.device,
            dtype=meshes.dtype,
        )
        rgb = recover_rgb_from_mesh_batch(
            reference,
            meshes,
            channel_means,
            offset=selected_offset,
            clamp=clamp,
        )
        if rgb.shape != (batch, 3, height, width) or not torch.isfinite(rgb).all():
            raise RuntimeError("GIR decoding produced invalid RGB output")
        if return_mesh:
            return {"rgb": rgb, "meshes": meshes}
        return rgb
