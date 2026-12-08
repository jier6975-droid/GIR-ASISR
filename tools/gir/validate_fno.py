#!/usr/bin/env python3
"""Validate a GIR FNO checkpoint on a manifest split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gir.recovery import recover_grayscale_from_mesh_batch  # noqa: E402
from gir.solver import solve_mesh_from_mu  # noqa: E402
from train_gir_fno import (  # noqa: E402
    ManifestOTDataset,
    _torch_load,
    build_model,
    iter_shape_batches,
    make_reference_grid,
    resolve_device,
    shape_aware_collate,
    vertex_mu,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Override data_params.manifest from the checkpoint.")
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, help="Maximum number of successful split samples.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--allow-identity",
        action="store_true",
        help="Explicitly allow smoke-only identity manifest entries.",
    )
    return parser


class ValidationTotals:
    def __init__(self) -> None:
        self.sample_count = 0
        self.mesh_squared_error = 0.0
        self.mesh_elements = 0
        self.mu_absolute_error = 0.0
        self.mu_elements = 0
        self.mu_max_abs = 0.0
        self.recovery_squared_error = 0.0
        self.recovery_elements = 0
        self.solve_recovery_squared_error = 0.0
        self.solve_recovery_elements = 0
        self.solve_mesh_absolute_error = 0.0
        self.solve_mesh_elements = 0

    def update(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        predicted_mu: torch.Tensor,
        target_mu: torch.Tensor,
        recovered: torch.Tensor,
        image: torch.Tensor,
        solved_mesh: torch.Tensor | None = None,
        solved_recovered: torch.Tensor | None = None,
    ) -> None:
        self.sample_count += int(prediction.shape[0])
        mesh_error = prediction - target
        self.mesh_squared_error += float(mesh_error.square().sum())
        self.mesh_elements += mesh_error.numel()
        mu_error = (predicted_mu - target_mu).abs()
        self.mu_absolute_error += float(mu_error.sum())
        self.mu_elements += mu_error.numel()
        self.mu_max_abs = max(self.mu_max_abs, float(predicted_mu.abs().max()))
        recovery_error = recovered - image
        self.recovery_squared_error += float(recovery_error.square().sum())
        self.recovery_elements += recovery_error.numel()
        if solved_mesh is not None:
            solve_mesh_error = solved_mesh - target
            self.solve_mesh_absolute_error += float(solve_mesh_error.abs().sum())
            self.solve_mesh_elements += solve_mesh_error.numel()
        if solved_recovered is not None:
            solve_recovery_error = solved_recovered - image
            self.solve_recovery_squared_error += float(solve_recovery_error.square().sum())
            self.solve_recovery_elements += solve_recovery_error.numel()

    def result(self) -> dict[str, float | int]:
        if self.sample_count == 0:
            raise RuntimeError("Validation processed no samples")
        return {
            "samples": self.sample_count,
            "mesh_mse": self.mesh_squared_error / self.mesh_elements,
            "mu_l1": self.mu_absolute_error / self.mu_elements,
            "mu_max_abs": self.mu_max_abs,
            "recovery_mse": self.recovery_squared_error / self.recovery_elements,
            "mu_solve_mesh_mae": (
                self.solve_mesh_absolute_error / self.solve_mesh_elements
                if self.solve_mesh_elements
                else None
            ),
            "mu_solve_recovery_mse": (
                self.solve_recovery_squared_error / self.solve_recovery_elements
                if self.solve_recovery_elements
                else None
            ),
        }


def validate(
    checkpoint_path: Path,
    manifest_override: Path | None,
    split: str,
    device: torch.device,
    limit: int | None,
    batch_size: int,
    allow_identity: bool,
) -> dict[str, Any]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    checkpoint = _torch_load(checkpoint_path, "cpu")
    if "model_state_dict" not in checkpoint or "config" not in checkpoint:
        raise ValueError("Checkpoint must contain model_state_dict and config")
    config = checkpoint["config"]
    if not isinstance(config, Mapping):
        raise ValueError("Checkpoint config must be a mapping")
    data_params = config.get("data_params")
    if not isinstance(data_params, Mapping):
        raise ValueError("Checkpoint config has no data_params mapping")
    manifest = manifest_override if manifest_override is not None else data_params.get("manifest")
    if manifest is None:
        raise ValueError("No manifest was provided and checkpoint config has no data_params.manifest")
    measure_eps = float(data_params.get("measure_eps", 1.0e-6))

    dataset = ManifestOTDataset(
        manifest_path=manifest,
        split=split,
        measure_eps=measure_eps,
        allow_identity=allow_identity,
        limit=limit,
        holdout_sizes=data_params.get("holdout_sizes") or data_params.get("exclude_sizes") or [],
        include_holdout=bool(data_params.get("include_holdout", False)),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(data_params.get("num_workers", 0)),
        pin_memory=bool(data_params.get("pin_memory", False)),
        collate_fn=shape_aware_collate,
    )
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()

    beltrami_eps = float(config.get("loss_params", {}).get("beltrami_eps", 1.0e-12))
    totals = ValidationTotals()
    with torch.no_grad():
        for collated in loader:
            for batch in iter_shape_batches(collated):
                density = batch["density"].to(device, non_blocking=True)
                target = batch["mesh"].to(device, non_blocking=True)
                image = batch["image"].to(device, non_blocking=True)
                means = batch["mean"].to(device, non_blocking=True)
                prediction = model(density)
                batch_count, _, height, width = prediction.shape
                reference = make_reference_grid(
                    batch_count, height, width, device=prediction.device, dtype=prediction.dtype
                )
                predicted_mu = vertex_mu(reference, prediction, beltrami_eps)
                target_mu = vertex_mu(reference, target, beltrami_eps)
                recovered = recover_grayscale_from_mesh_batch(
                    reference,
                    prediction,
                    channel_mean=means,
                    offset=measure_eps,
                    clamp=None,
                )
                solved_mesh = solve_mesh_from_mu(
                    predicted_mu,
                    grid_range=(0.0, 1.0),
                    boundary="square",
                    project=False,
                )
                solved_recovered = recover_grayscale_from_mesh_batch(
                    reference,
                    solved_mesh,
                    channel_mean=means,
                    offset=measure_eps,
                    clamp=None,
                )
                totals.update(
                    prediction,
                    target,
                    predicted_mu,
                    target_mu,
                    recovered,
                    image,
                    solved_mesh=solved_mesh,
                    solved_recovered=solved_recovered,
                )

    metrics = totals.result()
    return {
        "checkpoint": str(checkpoint_path),
        "manifest": str(dataset.manifest_path),
        "split": split,
        **metrics,
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    result = validate(
        checkpoint_path=args.checkpoint,
        manifest_override=args.manifest,
        split=args.split,
        device=resolve_device(args.device),
        limit=args.limit,
        batch_size=args.batch_size,
        allow_identity=args.allow_identity,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
