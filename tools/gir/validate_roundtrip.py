#!/usr/bin/env python3
"""Validate exact-OT and optional FNO μ roundtrips on a DIV2K GIR manifest."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gir.beltrami import compute_vertex_beltrami, create_reference_grid  # noqa: E402
from gir.recovery import recover_grayscale_from_mesh_batch  # noqa: E402
from gir.solver import solve_mesh_from_mu  # noqa: E402
from train_gir_fno import (  # noqa: E402
    ManifestOTDataset,
    _resolve_asset_path,
    _torch_load,
    build_model,
    canonicalize_manifest_entry,
    resolve_device,
)


DARK_THRESHOLD = 0.05


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_range(value: str) -> tuple[float, float]:
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("grid-range must be lower,upper")
    lower, upper = float(parts[0]), float(parts[1])
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise argparse.ArgumentTypeError("grid-range must be finite and increasing")
    return lower, upper


def load_channel_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array))


def psnr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    mse = float(torch.mean((reference - estimate) ** 2))
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def flip_ratio(mesh: torch.Tensor) -> float:
    grid = mesh.detach().cpu().numpy()
    p00 = np.moveaxis(grid[:, :-1, :-1], 0, -1)
    p10 = np.moveaxis(grid[:, :-1, 1:], 0, -1)
    p01 = np.moveaxis(grid[:, 1:, :-1], 0, -1)
    p11 = np.moveaxis(grid[:, 1:, 1:], 0, -1)

    def cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]

    areas = np.stack(
        (cross(p10 - p00, p01 - p00), cross(p01 - p11, p10 - p11)),
        axis=0,
    )
    return float(np.mean(areas >= 0.0))


def dark_mae(reference: torch.Tensor, estimate: torch.Tensor) -> float | None:
    mask = reference < DARK_THRESHOLD
    if not bool(mask.any()):
        return None
    return float((reference[mask] - estimate[mask]).abs().mean())


def recover_image(
    source: torch.Tensor,
    target: torch.Tensor,
    channel_mean: float,
    offset: float,
) -> torch.Tensor:
    return recover_grayscale_from_mesh_batch(
        source,
        target,
        channel_mean=channel_mean,
        offset=offset,
        clamp=None,
    )


def invert_measure(density: torch.Tensor, channel_mean: float, offset: float) -> torch.Tensor:
    return density * (channel_mean + offset) - offset


def evaluate_mesh_pair(
    reference: torch.Tensor,
    source_mesh: torch.Tensor,
    solved_mesh: torch.Tensor,
    image: torch.Tensor,
    channel_mean: float,
    offset: float,
    density: torch.Tensor | None = None,
) -> dict[str, float | None]:
    source_mu = compute_vertex_beltrami(reference, source_mesh)
    solved_mu = compute_vertex_beltrami(reference, solved_mesh)
    direct = recover_image(reference, source_mesh, channel_mean, offset)
    from_mu = recover_image(reference, solved_mesh, channel_mean, offset)
    metrics: dict[str, float | None] = {
        "mesh_mae": float((solved_mesh - source_mesh).abs().mean()),
        "mesh_mse": float(torch.mean((solved_mesh - source_mesh) ** 2)),
        "mu_l1": float((solved_mu - source_mu).abs().mean()),
        "source_flip_ratio": flip_ratio(source_mesh),
        "solved_flip_ratio": flip_ratio(solved_mesh),
        "direct_psnr": psnr(image, direct),
        "mu_psnr": psnr(image, from_mu),
        "direct_mae": float((image - direct).abs().mean()),
        "mu_mae": float((image - from_mu).abs().mean()),
        "dark_direct_mae": dark_mae(image, direct),
        "dark_mu_mae": dark_mae(image, from_mu),
    }
    if density is not None:
        from_rho = invert_measure(density, channel_mean, offset)
        metrics["rho_psnr"] = psnr(image, from_rho)
        metrics["rho_mae"] = float((image - from_rho).abs().mean())
        metrics["dark_rho_mae"] = dark_mae(image, from_rho)
        metrics["area_gap_mae"] = float((from_rho - direct).abs().mean())
    return metrics


def _average(values: Iterable[float | None]) -> float | None:
    numbers = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["size"])].append(row)
        grouped["all"].append(row)
    summary: dict[str, Any] = {}
    numeric_keys = [
        "mesh_mae",
        "mesh_mse",
        "mu_l1",
        "source_flip_ratio",
        "solved_flip_ratio",
        "direct_psnr",
        "mu_psnr",
        "direct_mae",
        "mu_mae",
        "dark_direct_mae",
        "dark_mu_mae",
        "rho_psnr",
        "rho_mae",
        "dark_rho_mae",
        "area_gap_mae",
    ]
    for size, items in grouped.items():
        summary[size] = {"samples": len(items)}
        for key in numeric_keys:
            summary[size][key] = _average(item.get(key) for item in items)
    return summary


def load_exact_samples(
    manifest_dir: Path,
    split: str,
    holdout_size: int | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    splits = ("train", "valid") if split in {"all", "both"} else (split,)
    entries: list[dict[str, Any]] = []
    for current in splits:
        dataset = ManifestOTDataset(
            manifest_path=manifest_dir,
            split=current,
            measure_eps=1e-6,
            allow_identity=False,
            holdout_sizes=[holdout_size] if holdout_size is not None else [],
            include_holdout=holdout_size is not None,
        )
        entries.extend(dataset.entries)
    if holdout_size is not None:
        entries = [entry for entry in entries if int(entry["size"]) == int(holdout_size)]
    entries.sort(key=lambda item: str(item.get("sample_id", "")))
    if limit is not None:
        entries = entries[:limit]
    return entries


def evaluate_exact(
    entries: list[dict[str, Any]],
    manifest_dir: Path,
    grid_range: tuple[float, float],
    boundaries: list[str],
) -> dict[str, Any]:
    reports: dict[str, list[dict[str, Any]]] = {boundary: [] for boundary in boundaries}
    for entry in entries:
        entry = canonicalize_manifest_entry(entry)
        channel_path = _resolve_asset_path(str(entry["channel_path"]), manifest_dir)
        image = load_channel_image(channel_path)
        mesh_path = _resolve_asset_path(str(entry["mesh_path"]), manifest_dir)
        mesh = torch.from_numpy(np.load(mesh_path, allow_pickle=False).astype(np.float32))
        density_path = _resolve_asset_path(str(entry["input_path"]), manifest_dir)
        density = torch.from_numpy(np.load(density_path, allow_pickle=False).astype(np.float32))
        if density.ndim == 3:
            density = density[0]
        height, width = mesh.shape[-2:]
        reference = create_reference_grid(1, height, width, grid_range=grid_range)[0]
        source_mu = compute_vertex_beltrami(reference.unsqueeze(0), mesh.unsqueeze(0))[0]
        channel_mean = float(entry["mean"])
        offset = float(entry.get("measure_eps", 1e-6))
        for boundary in boundaries:
            solved = solve_mesh_from_mu(
                source_mu,
                grid_range=grid_range,
                boundary=boundary,
                project=False,
            )
            metrics = evaluate_mesh_pair(
                reference,
                mesh,
                solved,
                image,
                channel_mean,
                offset,
                density=density,
            )
            metrics.update(
                {
                    "sample_id": entry.get("sample_id"),
                    "size": int(entry["size"]),
                    "split": entry.get("split"),
                    "boundary": boundary,
                    "channel_mean": channel_mean,
                    "source_mu_max_abs": float(source_mu.abs().max()),
                }
            )
            reports[boundary].append(metrics)
    return {
        boundary: {
            "samples": rows,
            "summary": summarize(rows),
        }
        for boundary, rows in reports.items()
    }


def evaluate_fno(
    entries: list[dict[str, Any]],
    checkpoint: Path,
    manifest_dir: Path,
    grid_range: tuple[float, float],
    boundary: str,
    device: torch.device,
) -> dict[str, Any]:
    payload = _torch_load(checkpoint, "cpu")
    config = payload["config"]
    model = build_model(config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    measure_eps = float(config.get("data_params", {}).get("measure_eps", 1e-6))
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for entry in entries:
            entry = canonicalize_manifest_entry(entry)
            density_path = _resolve_asset_path(str(entry["input_path"]), manifest_dir)
            mesh_path = _resolve_asset_path(str(entry["mesh_path"]), manifest_dir)
            channel_path = _resolve_asset_path(str(entry["channel_path"]), manifest_dir)
            density = torch.from_numpy(
                np.load(density_path, allow_pickle=False).astype(np.float32)
            )
            if density.ndim == 3:
                density = density[0]
            mesh = torch.from_numpy(np.load(mesh_path, allow_pickle=False).astype(np.float32))
            image = load_channel_image(channel_path)
            prediction = model(density.unsqueeze(-1).unsqueeze(0).to(device))[0].cpu()
            height, width = prediction.shape[-2:]
            reference = create_reference_grid(1, height, width, grid_range=grid_range)[0]
            predicted_mu = compute_vertex_beltrami(reference.unsqueeze(0), prediction.unsqueeze(0))[0]
            solved = solve_mesh_from_mu(
                predicted_mu,
                grid_range=grid_range,
                boundary=boundary,
                project=False,
            )
            metrics = evaluate_mesh_pair(
                reference,
                mesh,
                solved,
                image,
                float(entry["mean"]),
                measure_eps,
            )
            fno_direct = recover_image(reference, prediction, float(entry["mean"]), measure_eps)
            metrics.update(
                {
                    "sample_id": entry.get("sample_id"),
                    "size": int(entry["size"]),
                    "fno_mesh_mae": float((prediction - mesh).abs().mean()),
                    "fno_direct_psnr": psnr(image, fno_direct),
                    "fno_mu_max_abs": float(predicted_mu.abs().max()),
                }
            )
            rows.append(metrics)
    return {"samples": rows, "summary": summarize(rows)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("/root/Data/GIR_DIV2K_FNO_OT/manifests"),
    )
    parser.add_argument("--split", default="valid")
    parser.add_argument("--grid-range", type=parse_range, default=(0.0, 1.0))
    parser.add_argument("--boundaries", default="identity,square")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--holdout-size", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    boundaries = parse_csv(args.boundaries)
    if not boundaries:
        parser.error("--boundaries must contain at least one solver boundary")
    unknown = [item for item in boundaries if item not in {"identity", "square"}]
    if unknown:
        parser.error(f"unsupported boundaries: {unknown}")
    entries = load_exact_samples(
        args.manifest_dir.expanduser().resolve(),
        args.split,
        args.holdout_size,
        args.limit,
    )
    if not entries:
        raise SystemExit(f"no samples found for split={args.split!r}")
    report: dict[str, Any] = {
        "manifest_dir": str(args.manifest_dir.expanduser().resolve()),
        "split": args.split,
        "grid_range": list(args.grid_range),
        "sample_count": len(entries),
        "exact": evaluate_exact(
            entries,
            args.manifest_dir.expanduser().resolve(),
            args.grid_range,
            boundaries,
        ),
    }
    if args.checkpoint is not None:
        report["fno"] = evaluate_fno(
            entries,
            args.checkpoint.expanduser().resolve(),
            args.manifest_dir.expanduser().resolve(),
            args.grid_range,
            boundaries[0],
            resolve_device(args.device),
        )
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
