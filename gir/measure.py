"""Target-measure normalization for grayscale and RGB tensors."""

from __future__ import annotations

import math

import torch


def to_target_measure(
    image: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize each sample/channel to sum to ``H*W`` and return its mean.

    Args:
        image: Non-negative ``(C,H,W)`` or ``(B,C,H,W)`` tensor.
        eps: Non-negative offset added before normalization.

    Returns:
        A ``(measure, channel_mean)`` pair. Means have shape ``(C,)`` for an
        unbatched input and ``(B,C)`` for a batched input.
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"image must be a torch.Tensor, got {type(image).__name__}")
    if image.ndim not in (3, 4):
        raise ValueError(
            f"expected image shape (C,H,W) or (B,C,H,W), got {tuple(image.shape)}"
        )
    if image.shape[-2] < 1 or image.shape[-1] < 1:
        raise ValueError("image height and width must be positive")
    if not math.isfinite(float(eps)) or eps < 0:
        raise ValueError(f"eps must be finite and non-negative, got {eps!r}")

    if not torch.is_floating_point(image):
        image = image.to(torch.get_default_dtype())
    if not torch.isfinite(image).all():
        raise ValueError("image contains non-finite values")
    if torch.any(image < 0):
        raise ValueError("image must be non-negative")

    height, width = image.shape[-2:]
    channel_mean = image.mean(dim=(-2, -1))
    denominator = channel_mean + float(eps)
    if torch.any(denominator <= 0):
        raise ValueError("cannot normalize a zero-mass channel when eps is zero")

    measure = (image + float(eps)) / denominator[..., None, None]
    if not torch.isfinite(measure).all():
        raise RuntimeError("target-measure normalization produced non-finite values")

    expected_sum = float(height * width)
    # The algebra already has this sum; rescaling removes floating-point drift.
    actual_sum = measure.sum(dim=(-2, -1), keepdim=True)
    measure = measure * (expected_sum / actual_sum)
    return measure, channel_mean
