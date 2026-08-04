"""Self-contained Fourier neural operator used by the GIR codec."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Union

import torch
from torch import nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """Apply a learned low-frequency convolution in the 2-D Fourier domain."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
    ) -> None:
        super().__init__()
        for name, value in {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "modes1": modes1,
            "modes2": modes2,
        }.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes1, modes2)
        self.weights1 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))

    @staticmethod
    def compl_mul2d(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Multiply Fourier coefficients by complex channel-mixing weights."""
        return torch.einsum("bixy,ioxy->boxy", inputs, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B,Cin,H,W)`` to ``(B,Cout,H,W)``."""
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected (B,{self.in_channels},H,W), got {tuple(x.shape)}"
            )
        if not torch.is_floating_point(x) or not torch.isfinite(x).all():
            raise ValueError("spectral convolution input must be finite and floating point")

        batch, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(
            batch,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=x_ft.dtype,
            device=x.device,
        )

        # Keep positive and negative row frequencies disjoint on small inputs.
        modes1 = min(self.modes1, height // 2)
        modes2 = min(self.modes2, width // 2 + 1)
        if modes1 > 0 and modes2 > 0:
            weight1 = self.weights1[:, :, :modes1, :modes2].to(x_ft.dtype)
            weight2 = self.weights2[:, :, :modes1, :modes2].to(x_ft.dtype)
            out_ft[:, :, :modes1, :modes2] = self.compl_mul2d(
                x_ft[:, :, :modes1, :modes2], weight1
            )
            out_ft[:, :, -modes1:, :modes2] = self.compl_mul2d(
                x_ft[:, :, -modes1:, :modes2], weight2
            )
        return torch.fft.irfft2(out_ft, s=(height, width))


class FNO2d(nn.Module):
    """Map a scalar target measure ``(B,H,W,1)`` to a mesh ``(B,2,H,W)``."""

    def __init__(self, modes1: int, modes2: int, width: int) -> None:
        super().__init__()
        for name, value in {
            "modes1": modes1,
            "modes2": modes2,
            "width": width,
        }.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.fc0 = nn.Linear(3, width)
        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.conv2 = SpectralConv2d(width, width, modes1, modes2)
        self.conv3 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.w2 = nn.Conv2d(width, width, 1)
        self.w3 = nn.Conv2d(width, width, 1)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 2)

    def get_grid(
        self,
        shape: tuple[int, ...],
        device: Union[torch.device, str],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Create the FNO coordinate features with x increasing and y decreasing."""
        if len(shape) != 4:
            raise ValueError(f"expected a four-dimensional shape, got {shape}")
        batch, height, width = shape[:3]
        x = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
        y = torch.linspace(1.0, 0.0, height, device=device, dtype=dtype)
        grid_x = x.view(1, 1, width, 1).expand(batch, height, width, 1)
        grid_y = y.view(1, height, 1, 1).expand(batch, height, width, 1)
        return torch.cat((grid_x, grid_y), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run FNO inference on an input of shape ``(B,H,W,1)``."""
        if x.ndim != 4 or x.shape[-1] != 1:
            raise ValueError(f"expected input shape (B,H,W,1), got {tuple(x.shape)}")
        if not torch.is_floating_point(x) or not torch.isfinite(x).all():
            raise ValueError("FNO input must be finite and floating point")

        x = torch.cat((x, self.get_grid(tuple(x.shape), x.device, x.dtype)), dim=-1)
        x = self.fc0(x).permute(0, 3, 1, 2)
        for conv, pointwise in (
            (self.conv0, self.w0),
            (self.conv1, self.w1),
            (self.conv2, self.w2),
        ):
            x = F.gelu(conv(x) + pointwise(x))
        x = self.conv3(x) + self.w3(x)
        x = F.gelu(self.fc1(x.permute(0, 2, 3, 1)))
        output = self.fc2(x).permute(0, 3, 1, 2)
        if not torch.isfinite(output).all():
            raise RuntimeError("FNO produced non-finite mesh coordinates")
        return output


def _is_state_dict(value: Any) -> bool:
    return isinstance(value, Mapping) and bool(value) and all(
        isinstance(key, str) and isinstance(tensor, torch.Tensor)
        for key, tensor in value.items()
    )


def _strip_uniform_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = dict(state_dict)
    for prefix in ("module.", "model.", "fno."):
        if result and all(key.startswith(prefix) for key in result):
            result = {key[len(prefix) :]: value for key, value in result.items()}
    return result


def _infer_fno_config(state_dict: Mapping[str, torch.Tensor]) -> dict[str, int]:
    try:
        fc0 = state_dict["fc0.weight"]
        spectral = state_dict["conv0.weights1"]
    except KeyError as exc:
        raise ValueError(
            "checkpoint has no usable FNO config and its state dict cannot be inferred"
        ) from exc
    if fc0.ndim != 2 or fc0.shape[1] != 3 or spectral.ndim != 4:
        raise ValueError("state dict has incompatible FNO parameter shapes")
    width = int(fc0.shape[0])
    if spectral.shape[:2] != (width, width):
        raise ValueError("fc0 and spectral layer widths disagree in checkpoint")
    return {
        "modes1": int(spectral.shape[2]),
        "modes2": int(spectral.shape[3]),
        "width": width,
    }


def _extract_config(checkpoint: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for key in ("fno_config", "model_config", "model_params"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    config = checkpoint.get("config")
    if isinstance(config, Mapping):
        nested = config.get("model_params")
        return nested if isinstance(nested, Mapping) else config
    fno = checkpoint.get("fno")
    if isinstance(fno, Mapping):
        nested = fno.get("config")
        if isinstance(nested, Mapping):
            return nested
    return None


def _extract_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    if _is_state_dict(checkpoint):
        return checkpoint  # type: ignore[return-value]
    for key in ("model_state_dict", "fno_state_dict", "state_dict"):
        value = checkpoint.get(key)
        if _is_state_dict(value):
            return value  # type: ignore[return-value]
    fno = checkpoint.get("fno")
    if isinstance(fno, Mapping):
        for key in ("state_dict", "model_state_dict"):
            value = fno.get(key)
            if _is_state_dict(value):
                return value  # type: ignore[return-value]
    raise ValueError(
        "checkpoint must contain model_state_dict, fno_state_dict, state_dict, "
        "or a raw FNO state dict"
    )


def load_fno_checkpoint(
    path: Union[str, os.PathLike[str]],
    map_location: Any = "cpu",
) -> FNO2d:
    """Load an FNO from the original or GIR project checkpoint layout.

    Original checkpoints use ``config.model_params`` plus ``model_state_dict``.
    GIR checkpoints may use ``fno_config`` plus ``fno_state_dict``/``state_dict``,
    a nested ``fno`` mapping, or a raw state dict whose dimensions are inferred.
    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"FNO checkpoint does not exist: {path}")
    try:
        try:
            checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=map_location)
    except Exception as exc:
        raise RuntimeError(f"failed to read FNO checkpoint {path}: {exc}") from exc
    if not isinstance(checkpoint, Mapping):
        raise ValueError(
            f"FNO checkpoint must be a mapping, got {type(checkpoint).__name__}"
        )

    state_dict = _strip_uniform_prefix(_extract_state_dict(checkpoint))
    config_value = _extract_config(checkpoint)
    if config_value is None:
        model_config = _infer_fno_config(state_dict)
    else:
        missing = [
            key for key in ("modes1", "modes2", "width") if key not in config_value
        ]
        if missing:
            raise ValueError(f"FNO checkpoint config is missing keys: {missing}")
        model_config = {}
        for key in ("modes1", "modes2", "width"):
            value = config_value[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"FNO checkpoint config {key} must be a positive integer"
                )
            model_config[key] = value

    model = FNO2d(**model_config)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"FNO checkpoint state dict is incompatible: {exc}") from exc
    model.eval()
    return model
