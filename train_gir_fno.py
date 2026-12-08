#!/usr/bin/env python3
"""Train a shared scalar-density-to-mesh FNO on RGB channel supervision."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from gir.beltrami import compute_vertex_beltrami, create_reference_grid
from gir.fno import FNO2d
from gir.measure import to_target_measure


LOGGER = logging.getLogger("train_gir_fno")
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "gir" / "fno-div2k-rgb.yaml"
SUCCESS_STATUSES = {"ok", "success", "complete", "completed", "mu_complete", "mesh_converted"}
QUARANTINE_STATUSES = {"quarantine", "quarantined"}
SPLIT_ALIASES = {
    "train": {"train"},
    "val": {"val", "valid"},
    "valid": {"val", "valid"},
}
MANIFEST_FIELD_ALIASES = {
    "input_path": ("input_path", "measure_path"),
    "mesh_path": ("mesh_path", "mesh_norm_path"),
    "mean": ("mean", "channel_mean"),
}


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def deep_merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: Path, smoke: bool = False) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    config = copy.deepcopy(dict(loaded))
    if smoke:
        overrides = config.get("smoke_overrides")
        if not isinstance(overrides, Mapping):
            raise ValueError("Config has no smoke_overrides mapping")
        config = deep_merge(config, overrides)
        config["smoke"] = True
    return config


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested ({requested}) but is not available")
    return device


def _resolve_manifest_path(path: str | os.PathLike[str]) -> Path:
    manifest = Path(path).expanduser()
    if not manifest.is_absolute():
        manifest = REPO_ROOT / manifest
    return manifest.resolve()


def _resolve_asset_path(value: str, manifest_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_dir / path
    return path.resolve()


def _as_hw(array: np.ndarray, label: str) -> np.ndarray:
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[0] == 1:
        return array[0]
    if array.ndim == 3 and array.shape[-1] == 1:
        return array[..., 0]
    raise ValueError(f"{label} must have shape (H,W), (1,H,W), or (H,W,1); got {array.shape}")


def _measure_from_image(image_chw: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    result = to_target_measure(image_chw, eps=eps)
    if isinstance(result, tuple):
        return result
    # Compatibility with the historical GIR helper, which returned only a measure.
    return result, image_chw.mean(dim=(-2, -1))


def _split_matches(entry_split: Any, requested: str) -> bool:
    accepted = SPLIT_ALIASES.get(requested, {requested})
    return str(entry_split) in accepted


def _first_present(entry: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        value = entry.get(name)
        if value is not None:
            return value
    return None


def canonicalize_manifest_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a manifest row and fill FNO field aliases used by this trainer."""
    normalized = dict(entry)
    for canonical, aliases in MANIFEST_FIELD_ALIASES.items():
        if normalized.get(canonical) is None:
            value = _first_present(entry, aliases)
            if value is not None:
                normalized[canonical] = value
    return normalized


def _iter_manifest_files(manifest_path: Path) -> list[Path]:
    if manifest_path.is_file():
        return [manifest_path]
    if not manifest_path.is_dir():
        raise FileNotFoundError(f"Manifest does not exist: {manifest_path}")
    files = sorted(
        path
        for path in manifest_path.glob("*.jsonl")
        if path.name not in {"failed.jsonl", "quarantine.jsonl"}
    )
    if not files:
        raise FileNotFoundError(f"No JSONL manifests found in {manifest_path}")
    return files


class ManifestOTDataset(Dataset):
    """Read successful density/mesh pairs from a JSONL preparation manifest."""

    def __init__(
        self,
        manifest_path: str | os.PathLike[str],
        split: str,
        measure_eps: float,
        allow_identity: bool = False,
        limit: int | None = None,
        holdout_sizes: Sequence[int] | None = None,
        include_holdout: bool = False,
    ) -> None:
        self.manifest_path = _resolve_manifest_path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest does not exist: {self.manifest_path}")
        self.manifest_dir = (
            self.manifest_path if self.manifest_path.is_dir() else self.manifest_path.parent
        )
        self.split = split
        self.measure_eps = float(measure_eps)
        self.holdout_sizes = {int(size) for size in (holdout_sizes or [])}
        self.entries: list[dict[str, Any]] = []

        for source in _iter_manifest_files(self.manifest_path):
            with source.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        raw_entry = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON at {source}:{line_number}") from exc
                    entry = canonicalize_manifest_entry(raw_entry)
                    status = str(entry.get("status", ""))
                    if status in QUARANTINE_STATUSES:
                        continue
                    if not _split_matches(entry.get("split"), split):
                        continue
                    if status not in SUCCESS_STATUSES:
                        continue
                    if entry.get("backend") == "identity" and not allow_identity:
                        raise ValueError(
                            "Identity meshes are smoke-only. Set data_params.allow_identity=true "
                            "only for an explicit test run."
                        )
                    for field in ("input_path", "mesh_path", "size", "mean"):
                        if entry.get(field) is None:
                            raise ValueError(
                                f"Successful manifest entry is missing {field}: {source}:{line_number}"
                            )
                    size = int(entry["size"])
                    if self.holdout_sizes and size in self.holdout_sizes and not include_holdout:
                        continue
                    entry["_line_number"] = line_number
                    entry["_source_manifest"] = str(source)
                    self.entries.append(entry)
                    if limit is not None and len(self.entries) >= limit:
                        break
            if limit is not None and len(self.entries) >= limit:
                break

        if not self.entries:
            raise ValueError(f"No successful split={split!r} samples found in {self.manifest_path}")
        self.shapes = [(int(entry["size"]), int(entry["size"])) for entry in self.entries]

    def __len__(self) -> int:
        return len(self.entries)

    def _load_density(self, entry: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None]:
        path = _resolve_asset_path(str(entry["input_path"]), self.manifest_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Missing input asset referenced by manifest: {path}")
        raw_image: torch.Tensor | None = None
        if path.suffix.lower() == ".npy":
            array = _as_hw(np.load(path, allow_pickle=False), str(path)).astype(np.float32, copy=False)
            tensor = torch.from_numpy(np.ascontiguousarray(array))
        else:
            with Image.open(path) as image:
                array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            raw_image = tensor

        if bool(entry.get("input_is_measure", path.suffix.lower() == ".npy")):
            density = tensor
        else:
            raw_image = tensor
            density, _ = _measure_from_image(raw_image.unsqueeze(0), self.measure_eps)
            density = density.squeeze(0)
        return density.float(), raw_image

    def _load_image(
        self,
        entry: Mapping[str, Any],
        density: torch.Tensor,
        raw_input: torch.Tensor | None,
    ) -> torch.Tensor:
        channel_value = entry.get("channel_path")
        if channel_value:
            channel_path = _resolve_asset_path(str(channel_value), self.manifest_dir)
            if channel_path.is_file():
                with Image.open(channel_path) as image:
                    array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
                return torch.from_numpy(np.ascontiguousarray(array))
        if raw_input is not None:
            return raw_input
        mean = float(entry["mean"])
        eps = float(entry.get("measure_eps", self.measure_eps))
        return density * (mean + eps) - eps

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        density, raw_input = self._load_density(entry)
        mesh_path = _resolve_asset_path(str(entry["mesh_path"]), self.manifest_dir)
        if not mesh_path.is_file():
            raise FileNotFoundError(f"Missing mesh asset referenced by manifest: {mesh_path}")
        mesh_array = np.load(mesh_path, allow_pickle=False).astype(np.float32, copy=False)
        if mesh_array.ndim != 3 or mesh_array.shape[0] != 2:
            raise ValueError(f"Mesh must have shape (2,H,W), got {mesh_array.shape}: {mesh_path}")
        mesh = torch.from_numpy(np.ascontiguousarray(mesh_array))
        if density.shape != tuple(mesh.shape[-2:]):
            raise ValueError(
                f"Input/mesh spatial mismatch at manifest line {entry['_line_number']}: "
                f"{tuple(density.shape)} versus {tuple(mesh.shape[-2:])}"
            )
        if not torch.isfinite(density).all() or not torch.isfinite(mesh).all():
            raise ValueError(f"Non-finite input or mesh at manifest line {entry['_line_number']}")
        image = self._load_image(entry, density, raw_input).float()
        return {
            "density": density.unsqueeze(-1),  # (H,W,1)
            "mesh": mesh,  # (2,H,W)
            "image": image,  # (H,W)
            "mean": torch.tensor(float(entry["mean"]), dtype=torch.float32),
            "metadata": entry,
        }


class SyntheticIdentityDataset(Dataset):
    """Small in-memory identity target used only by --smoke."""

    def __init__(self, sample_count: int, size: int, seed: int, measure_eps: float) -> None:
        if sample_count < 1 or size < 4:
            raise ValueError("Synthetic smoke data requires sample_count >= 1 and size >= 4")
        generator = torch.Generator().manual_seed(seed)
        self.samples: list[dict[str, Any]] = []
        reference = make_reference_grid(1, size, size, torch.device("cpu"), torch.float32)[0]
        for index in range(sample_count):
            image = torch.rand((1, size, size), generator=generator)
            density, mean = _measure_from_image(image, measure_eps)
            self.samples.append(
                {
                    "density": density.squeeze(0).unsqueeze(-1),
                    "mesh": reference.clone(),
                    "image": image.squeeze(0),
                    "mean": mean.reshape(-1)[0],
                    "metadata": {"sample_id": f"synthetic_{index}", "backend": "identity"},
                }
            )
        self.shapes = [(size, size)] * sample_count

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]


class ShapeBucketBatchSampler(Sampler):
    """Create batches containing only samples of the same spatial shape."""

    def __init__(
        self,
        shapes: Sequence[tuple[int, int]],
        batch_size: int,
        shuffle: bool,
        seed: int,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, shape in enumerate(shapes):
            self.buckets[tuple(shape)].append(index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        for indices_value in self.buckets.values():
            indices = list(indices_value)
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        total = 0
        for indices in self.buckets.values():
            if self.drop_last:
                total += len(indices) // self.batch_size
            else:
                total += math.ceil(len(indices) / self.batch_size)
        return total


def _stack_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "density": torch.stack([sample["density"] for sample in samples]),
        "mesh": torch.stack([sample["mesh"] for sample in samples]),
        "image": torch.stack([sample["image"] for sample in samples]),
        "mean": torch.stack([sample["mean"] for sample in samples]),
        "metadata": [sample["metadata"] for sample in samples],
    }


def shape_aware_collate(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any] | list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[tuple(sample["density"].shape[:2])].append(sample)
    batches = [_stack_samples(group) for group in grouped.values()]
    return batches[0] if len(batches) == 1 else batches


def iter_shape_batches(batch: dict[str, Any] | list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    if isinstance(batch, list):
        yield from batch
    else:
        yield batch


def make_reference_grid(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize the core helper's optional batch convention to (B,2,H,W)."""
    try:
        grid = create_reference_grid(
            batch_size,
            height,
            width,
            grid_range=(0.0, 1.0),
            device=device,
            dtype=dtype,
        )
    except TypeError:
        grid = create_reference_grid(height, width, device=device, dtype=dtype)
    if not isinstance(grid, torch.Tensor):
        grid = torch.as_tensor(grid, device=device, dtype=dtype)
    else:
        grid = grid.to(device=device, dtype=dtype)
    if grid.ndim == 3 and grid.shape == (2, height, width):
        grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1)
    if grid.shape != (batch_size, 2, height, width):
        raise ValueError(
            "create_reference_grid returned an incompatible shape: "
            f"{tuple(grid.shape)}, expected {(batch_size, 2, height, width)}"
        )
    return grid


def triangle_areas(mesh: torch.Tensor) -> torch.Tensor:
    if mesh.ndim != 4 or mesh.shape[1] != 2:
        raise ValueError(f"Expected mesh (B,2,H,W), got {tuple(mesh.shape)}")
    p00 = mesh[:, :, :-1, :-1]
    p10 = mesh[:, :, :-1, 1:]
    p01 = mesh[:, :, 1:, :-1]
    p11 = mesh[:, :, 1:, 1:]

    def area(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        ab = b - a
        ac = c - a
        return 0.5 * torch.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])

    return torch.stack((area(p00, p10, p01), area(p11, p01, p10)), dim=1)


def vertex_mu(reference: torch.Tensor, mesh: torch.Tensor, epsilon: float) -> torch.Tensor:
    try:
        mu = compute_vertex_beltrami(reference, mesh, epsilon=epsilon)
    except TypeError:
        mu = compute_vertex_beltrami(reference, mesh, eps=epsilon)
    if not isinstance(mu, torch.Tensor):
        mu = torch.as_tensor(mu, device=mesh.device)
    if not torch.is_complex(mu):
        if mu.ndim >= 3 and mu.shape[-3] == 2:
            mu = torch.complex(mu.select(-3, 0), mu.select(-3, 1))
        else:
            raise ValueError("compute_vertex_beltrami must return complex values or real/imag channels")
    if mu.ndim == 4 and mu.shape[1] == 1:
        mu = mu[:, 0]
    if mu.shape != (mesh.shape[0], mesh.shape[2], mesh.shape[3]):
        raise ValueError(f"Unexpected vertex Beltrami shape: {tuple(mu.shape)}")
    return mu


def compute_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_params: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    mesh_mse = F.mse_loss(prediction, target)
    area_mse = F.mse_loss(triangle_areas(prediction), triangle_areas(target))
    batch_size, _, height, width = prediction.shape
    reference = make_reference_grid(batch_size, height, width, prediction.device, prediction.dtype)
    mu = vertex_mu(reference, prediction, float(loss_params.get("beltrami_eps", 1.0e-12)))
    magnitude = mu.abs()
    mu_limit = float(loss_params.get("mu_limit", 0.99))
    barrier_type = str(loss_params.get("mu_barrier_type", "hinge"))
    if barrier_type == "hinge":
        mu_barrier = F.relu(magnitude - mu_limit).square().mean()
    elif barrier_type == "softplus":
        sharpness = float(loss_params.get("mu_barrier_sharpness", 20.0))
        mu_barrier = F.softplus((magnitude - mu_limit) * sharpness).mean() / sharpness
    else:
        raise ValueError(f"Unsupported mu_barrier_type: {barrier_type}")

    total = (
        float(loss_params.get("mesh_mse_weight", 1.0)) * mesh_mse
        + float(loss_params.get("area_weight", 0.0)) * area_mse
        + float(loss_params.get("mu_barrier_weight", 0.0)) * mu_barrier
    )
    return {
        "total": total,
        "mesh_mse": mesh_mse,
        "area_mse": area_mse,
        "mu_barrier": mu_barrier,
        "mu_mean_abs": magnitude.mean(),
        "mu_max_abs": magnitude.max(),
    }


def build_dataset(config: Mapping[str, Any], split: str) -> Dataset:
    data = config["data_params"]
    if data.get("synthetic", False):
        count_key = "synthetic_train_samples" if split == "train" else "synthetic_val_samples"
        return SyntheticIdentityDataset(
            sample_count=int(data[count_key]),
            size=int(data["synthetic_size"]),
            seed=int(config["seed"]) + (0 if split == "train" else 10000),
            measure_eps=float(data["measure_eps"]),
        )
    return ManifestOTDataset(
        manifest_path=data["manifest"],
        split=split,
        measure_eps=float(data["measure_eps"]),
        allow_identity=bool(data.get("allow_identity", False)),
        holdout_sizes=data.get("holdout_sizes") or data.get("exclude_sizes") or [],
        include_holdout=bool(data.get("include_holdout", False)),
    )


def build_loader(dataset: Dataset, config: Mapping[str, Any], train: bool) -> DataLoader:
    data = config["data_params"]
    train_params = config["train_params"]
    batch_size = int(train_params["batch_size"])
    common = {
        "dataset": dataset,
        "num_workers": int(data.get("num_workers", 0)),
        "pin_memory": bool(data.get("pin_memory", False)),
        "collate_fn": shape_aware_collate,
    }
    if bool(data.get("bucket_by_shape", True)):
        sampler = ShapeBucketBatchSampler(
            shapes=getattr(dataset, "shapes"),
            batch_size=batch_size,
            shuffle=train,
            seed=int(config["seed"]),
            drop_last=False,
        )
        return DataLoader(batch_sampler=sampler, **common)
    return DataLoader(batch_size=batch_size, shuffle=train, **common)


def build_model(config: Mapping[str, Any]) -> FNO2d:
    model_params = config["model_params"]
    return FNO2d(
        modes1=int(model_params["modes1"]),
        modes2=int(model_params["modes2"]),
        width=int(model_params["width"]),
    )


def build_optimizer(model: nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    params = config["optimizer_params"]
    name = str(params.get("name", "adamw")).lower()
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(params["lr"]),
            weight_decay=float(params.get("weight_decay", 0.0)),
        )
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=float(params["lr"]),
            weight_decay=float(params.get("weight_decay", 0.0)),
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
) -> torch.optim.lr_scheduler._LRScheduler | None:
    params = config.get("scheduler_params", {"name": "none"})
    name = str(params.get("name", "none")).lower()
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(config["train_params"]["epochs"])),
            eta_min=float(params.get("min_lr", 0.0)),
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(params["step_size"]),
            gamma=float(params.get("gamma", 0.5)),
        )
    raise ValueError(f"Unsupported scheduler: {name}")


class MetricAccumulator:
    def __init__(self) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.count = 0
        self.max_mu = 0.0

    def update(self, losses: Mapping[str, torch.Tensor], batch_size: int) -> None:
        for key, value in losses.items():
            if key == "mu_max_abs":
                self.max_mu = max(self.max_mu, float(value.detach()))
            else:
                self.sums[key] += float(value.detach()) * batch_size
        self.count += batch_size

    def result(self) -> dict[str, float]:
        if self.count == 0:
            raise RuntimeError("No samples were processed")
        result = {key: value / self.count for key, value in self.sums.items()}
        result["mu_max_abs"] = self.max_mu
        return result


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_params: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
    log_every: int,
) -> tuple[dict[str, float], int]:
    training = optimizer is not None
    model.train(training)
    accumulator = MetricAccumulator()
    optimizer_steps = 0
    outer_step = 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for collated in loader:
            for batch in iter_shape_batches(collated):
                outer_step += 1
                density = batch["density"].to(device, non_blocking=True)
                target = batch["mesh"].to(device, non_blocking=True)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                prediction = model(density)
                losses = compute_losses(prediction, target, loss_params)
                if training:
                    losses["total"].backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    optimizer_steps += 1
                accumulator.update(losses, int(density.shape[0]))
                if training and log_every > 0 and outer_step % log_every == 0:
                    LOGGER.info(
                        "step=%d total=%.6g mesh_mse=%.6g",
                        outer_step,
                        float(losses["total"].detach()),
                        float(losses["mesh_mse"].detach()),
                    )
    return accumulator.result(), optimizer_steps


def _torch_load(path: Path, map_location: Any) -> Mapping[str, Any]:
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Checkpoint must be a mapping: {path}")
    return checkpoint


def atomic_torch_save(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt.tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(dict(value), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    config: Mapping[str, Any],
    epoch: int,
    best_val_loss: float,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": copy.deepcopy(dict(config)),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
    }


def restore_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    device: torch.device,
) -> tuple[int, float]:
    checkpoint = _torch_load(path, device)
    for key in ("model_state_dict", "config", "epoch", "best_val_loss"):
        if key not in checkpoint:
            raise ValueError(f"Resume checkpoint is missing {key}: {path}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return int(checkpoint["epoch"]) + 1, float(checkpoint["best_val_loss"])


def append_metrics(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), sort_keys=True) + "\n")


def train(
    config: Mapping[str, Any],
    resume: Path | None = None,
) -> tuple[nn.Module, Dataset, Path, int]:
    seed = int(config["seed"])
    set_seed(seed, deterministic=bool(config.get("deterministic", True)))
    device = resolve_device(str(config.get("device", "auto")))
    LOGGER.info("device=%s seed=%d", device, seed)

    train_dataset = build_dataset(config, "train")
    val_dataset = build_dataset(config, "val")
    train_loader = build_loader(train_dataset, config, train=True)
    val_loader = build_loader(val_dataset, config, train=False)
    LOGGER.info("samples train=%d val=%d", len(train_dataset), len(val_dataset))

    model = build_model(config).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    start_epoch = 0
    best_val_loss = float("inf")
    if resume is not None:
        start_epoch, best_val_loss = restore_checkpoint(
            resume.expanduser().resolve(), model, optimizer, scheduler, device
        )
        LOGGER.info("resumed=%s start_epoch=%d best_val_loss=%.6g", resume, start_epoch, best_val_loss)

    train_params = config["train_params"]
    epochs = int(train_params["epochs"])
    checkpoint_dir = Path(str(train_params["checkpoint_dir"])).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint_dir / "metrics.jsonl"
    total_optimizer_steps = 0

    for epoch in range(start_epoch, epochs):
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        train_metrics, optimizer_steps = run_epoch(
            model,
            train_loader,
            device,
            config["loss_params"],
            optimizer=optimizer,
            grad_clip=float(train_params.get("grad_clip", 0.0)),
            log_every=int(train_params.get("log_every", 0)),
        )
        total_optimizer_steps += optimizer_steps
        val_metrics, _ = run_epoch(
            model,
            val_loader,
            device,
            config["loss_params"],
            optimizer=None,
            grad_clip=0.0,
            log_every=0,
        )
        if scheduler is not None:
            scheduler.step()

        val_loss = val_metrics["total"]
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
        payload = checkpoint_payload(model, optimizer, scheduler, config, epoch, best_val_loss)
        atomic_torch_save(payload, checkpoint_dir / "last.pt")
        if improved:
            atomic_torch_save(payload, checkpoint_dir / "best.pt")
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
            "best_val_loss": best_val_loss,
        }
        append_metrics(metrics_path, record)
        LOGGER.info(
            "epoch=%d/%d train=%.6g val=%.6g mesh_val=%.6g best=%.6g",
            epoch + 1,
            epochs,
            train_metrics["total"],
            val_loss,
            val_metrics["mesh_mse"],
            best_val_loss,
        )

    if start_epoch >= epochs:
        LOGGER.warning("No epochs ran because resume epoch is already >= configured epochs")
    return model, val_dataset, checkpoint_dir / "last.pt", total_optimizer_steps


def verify_smoke_reload(
    trained_model: nn.Module,
    val_dataset: Dataset,
    checkpoint_path: Path,
    optimizer_steps: int,
) -> None:
    if optimizer_steps < 1:
        raise RuntimeError("Smoke test did not perform a backward/optimizer step")
    checkpoint = _torch_load(checkpoint_path, "cpu")
    for key in ("model_state_dict", "config", "epoch", "best_val_loss"):
        if key not in checkpoint:
            raise RuntimeError(f"Smoke checkpoint reload is missing {key}")
    reloaded = build_model(checkpoint["config"])
    reloaded.load_state_dict(checkpoint["model_state_dict"], strict=True)
    trained_model = trained_model.to("cpu").eval()
    reloaded.eval()
    batch = _stack_samples([val_dataset[0]])
    with torch.no_grad():
        expected = trained_model(batch["density"])
        actual = reloaded(batch["density"])
    if not torch.isfinite(actual).all() or not torch.allclose(expected, actual, atol=1.0e-6, rtol=1.0e-5):
        raise RuntimeError("Reloaded smoke checkpoint does not reproduce the trained model output")
    LOGGER.info("smoke passed: forward/backward and checkpoint reload verified at %s", checkpoint_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Apply smoke_overrides and run a real synthetic forward/backward/checkpoint reload.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config_path = args.config.expanduser().resolve()
    config = load_config(config_path, smoke=args.smoke)
    model, val_dataset, checkpoint_path, optimizer_steps = train(config, resume=args.resume)
    if args.smoke:
        verify_smoke_reload(model, val_dataset, checkpoint_path, optimizer_steps)


if __name__ == "__main__":
    main()
