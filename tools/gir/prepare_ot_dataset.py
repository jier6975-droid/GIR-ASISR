#!/usr/bin/env python3
"""Prepare RGB DIV2K patches and exact-OT mesh supervision for GIR FNO."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path("/root/Data/GIR_DIV2K_OT")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CHANNEL_NAMES = ("R", "G", "B")


def parse_sizes(value: str) -> list[int]:
    try:
        sizes = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--sizes must be comma-separated integers") from exc
    if not sizes or any(size < 2 for size in sizes):
        raise argparse.ArgumentTypeError("--sizes must contain integers >= 2")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract deterministic DIV2K RGB channel patches, save target measures, "
            "and generate OT meshes. The external backend is the production default; "
            "identity is only for smoke tests."
        )
    )
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory containing DIV2K HR images.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--backend", choices=("external", "identity"), default="external")
    parser.add_argument("--sizes", type=parse_sizes, default=parse_sizes("48,64,96,128,192"))
    parser.add_argument("--patches-per-image", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--measure-eps", type=float, default=1.0e-6)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")

    external = parser.add_argument_group("external OT backend")
    external.add_argument("--ot-executable", type=Path, help="OT-Semi-SR batch OT executable.")
    external.add_argument("--ot-root", type=Path, help="OT-Semi-SR repository root used as the process cwd.")
    external.add_argument("--ot-workers", type=int, default=8)
    external.add_argument("--ot-timeout", type=int, default=300, help="Per-mesh timeout passed to OT, in seconds.")
    external.add_argument("--ot-batch-size", type=int, default=32)
    external.add_argument(
        "--ot-retries",
        type=int,
        default=2,
        help="Number of times to retry failed exact-OT samples.",
    )
    external.add_argument(
        "--subprocess-timeout",
        type=float,
        default=0.0,
        help="Outer timeout per batch; 0 derives it from per-mesh timeout and workers.",
    )
    external.add_argument(
        "--mesh-extent",
        type=float,
        default=10.0,
        help="Width of the OT-Semi-SR source square (the reference scripts use 10).",
    )
    external.add_argument(
        "--keep-external-workdirs",
        action="store_true",
        help="Keep failed external work directories under output-dir/external_failures.",
    )
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    args.image_dir = args.image_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.image_dir.is_dir():
        parser.error(f"--image-dir is not a directory: {args.image_dir}")
    if args.output_dir == REPO_ROOT or REPO_ROOT in args.output_dir.parents:
        parser.error("--output-dir must be outside the repository; generated data must not be placed in git")
    if args.patches_per_image < 1:
        parser.error("--patches-per-image must be >= 1")
    if not 0.0 <= args.val_ratio < 1.0:
        parser.error("--val-ratio must be in [0, 1)")
    if args.measure_eps <= 0:
        parser.error("--measure-eps must be positive")
    if args.skip_existing and args.overwrite:
        parser.error("--skip-existing and --overwrite are mutually exclusive")
    manifest = args.output_dir / "manifest.jsonl"
    if manifest.exists() and not (args.skip_existing or args.overwrite):
        parser.error(f"{manifest} already exists; pass --skip-existing or --overwrite explicitly")

    if args.backend == "identity":
        print("WARNING: backend=identity creates no OT supervision and is only valid for smoke/tests.")
        return

    if args.ot_root is None or args.ot_executable is None:
        parser.error("backend=external requires both --ot-root and --ot-executable")
    args.ot_root = args.ot_root.expanduser().resolve()
    if not args.ot_root.is_dir():
        parser.error(f"--ot-root is not a directory: {args.ot_root}")
    executable = args.ot_executable.expanduser()
    if not executable.is_absolute():
        executable = args.ot_root / executable
    args.ot_executable = executable.resolve()
    if not args.ot_executable.is_file():
        parser.error(f"--ot-executable does not exist: {args.ot_executable}")
    if not os.access(args.ot_executable, os.X_OK):
        parser.error(f"--ot-executable is not executable: {args.ot_executable}")
    if args.ot_workers < 1 or args.ot_workers > 128:
        parser.error("--ot-workers must be in [1, 128]")
    if args.ot_timeout < 1 or args.ot_batch_size < 1:
        parser.error("--ot-timeout and --ot-batch-size must be >= 1")
    if args.ot_retries < 0:
        parser.error("--ot-retries must be >= 0")
    if args.mesh_extent <= 0:
        parser.error("--mesh-extent must be positive")


def _collect_images(image_dir: Path) -> list[Path]:
    images = sorted(
        (path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.relative_to(image_dir).as_posix(),
    )
    if not images:
        raise RuntimeError(f"No supported images found under {image_dir}")
    return images


def _split_images(images: list[Path], seed: int, val_ratio: float) -> dict[Path, str]:
    shuffled = list(images)
    random.Random(seed).shuffle(shuffled)
    if val_ratio == 0.0 or len(images) == 1:
        val_count = 0
    else:
        val_count = max(1, int(round(len(images) * val_ratio)))
        val_count = min(val_count, len(images) - 1)
    val_images = set(shuffled[:val_count])
    return {path: ("val" if path in val_images else "train") for path in images}


def _image_rng(seed: int, relative_path: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{relative_path}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _safe_stem(path: Path) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)
    return cleaned[:80] or "image"


def _relative(path: Path, output_dir: Path) -> str:
    return path.relative_to(output_dir).as_posix()


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as handle:
        temporary = Path(handle.name)
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)


def _atomic_save_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        Image.fromarray(array, mode="L").save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _target_measure(channel: np.ndarray, eps: float) -> np.ndarray:
    image = channel.astype(np.float32) / 255.0
    density = image + np.float32(eps)
    density *= np.float32(image.size) / density.sum(dtype=np.float64)
    return density.astype(np.float32, copy=False)


def _identity_mesh(size: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)
    y = np.linspace(1.0, 0.0, size, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    return np.stack((grid_x, grid_y), axis=0)


def _valid_mesh(path: Path, size: int) -> bool:
    try:
        mesh = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return False
    return mesh.shape == (2, size, size) and np.isfinite(mesh).all()


def _base_record(
    *,
    sample_id: str,
    source_image: Path,
    split: str,
    crop: dict[str, int],
    channel: str,
    size: int,
    mean: float,
    channel_path: Path,
    density_path: Path,
    mesh_path: Path,
    output_dir: Path,
    backend: str,
    measure_eps: float,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "source_image": str(source_image),
        "split": split,
        "crop": crop,
        "channel": channel,
        "size": size,
        "mean": mean,
        "channel_path": _relative(channel_path, output_dir),
        "input_path": _relative(density_path, output_dir),
        "input_is_measure": True,
        "mesh_path": _relative(mesh_path, output_dir),
        "mesh_normalized": True,
        "measure_eps": measure_eps,
        "backend": backend,
        "status": "pending",
    }


def _prepare_assets(
    images: list[Path],
    splits: dict[Path, str],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    external_tasks: list[dict[str, Any]] = []

    for image_index, image_path in enumerate(images):
        relative_source = image_path.relative_to(args.image_dir).as_posix()
        split = splits[image_path]
        rng = _image_rng(args.seed, relative_source)
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        height, width = rgb.shape[:2]

        for patch_index in range(args.patches_per_image):
            size = args.sizes[patch_index % len(args.sizes)]
            if height < size or width < size:
                for channel in CHANNEL_NAMES:
                    records.append(
                        {
                            "sample_id": f"{image_index:04d}_{_safe_stem(image_path)}_p{patch_index:03d}_{channel}",
                            "source_image": str(image_path),
                            "split": split,
                            "crop": None,
                            "channel": channel,
                            "size": size,
                            "mean": None,
                            "input_path": None,
                            "mesh_path": None,
                            "backend": args.backend,
                            "status": "failed",
                            "error": f"source image {width}x{height} is smaller than requested {size}x{size}",
                        }
                    )
                continue

            x = rng.randint(0, width - size)
            y = rng.randint(0, height - size)
            crop = rgb[y : y + size, x : x + size]
            crop_info = {"x": x, "y": y, "width": size, "height": size}
            patch_stem = (
                f"{image_index:04d}_{_safe_stem(image_path)}_p{patch_index:03d}"
                f"_s{size}_x{x}_y{y}"
            )

            for channel_index, channel in enumerate(CHANNEL_NAMES):
                sample_id = f"{patch_stem}_{channel}"
                channel_array = crop[:, :, channel_index]
                channel_path = args.output_dir / "channels" / split / str(size) / f"{sample_id}.png"
                density_path = args.output_dir / "measures" / split / str(size) / f"{sample_id}.npy"
                mesh_path = args.output_dir / "meshes" / split / str(size) / f"{sample_id}.npy"
                record = _base_record(
                    sample_id=sample_id,
                    source_image=image_path,
                    split=split,
                    crop=crop_info,
                    channel=channel,
                    size=size,
                    mean=float(channel_array.astype(np.float32).mean() / 255.0),
                    channel_path=channel_path,
                    density_path=density_path,
                    mesh_path=mesh_path,
                    output_dir=args.output_dir,
                    backend=args.backend,
                    measure_eps=args.measure_eps,
                )
                records.append(record)

                complete = channel_path.is_file() and density_path.is_file() and _valid_mesh(mesh_path, size)
                if args.skip_existing and complete:
                    record["status"] = "ok"
                    record["skipped_existing"] = True
                    continue

                for path in (channel_path, density_path, mesh_path):
                    if path.exists() and not (args.skip_existing or args.overwrite):
                        raise FileExistsError(f"{path} exists; pass --skip-existing or --overwrite")
                _atomic_save_png(channel_path, channel_array)
                _atomic_save_npy(density_path, _target_measure(channel_array, args.measure_eps))

                if args.backend == "identity":
                    _atomic_save_npy(mesh_path, _identity_mesh(size))
                    record["status"] = "ok"
                    record["identity_only"] = True
                else:
                    external_tasks.append(
                        {
                            "record": record,
                            "channel_path": channel_path,
                            "mesh_path": mesh_path,
                            "input_stem": f"{sample_id}_org_input",
                        }
                    )

    return records, external_tasks


def _write_image_mesh(image_path: Path, mesh_path: Path, size: int, extent: float) -> None:
    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("L").resize((size, size)), dtype=np.uint8)
    half = extent / 2.0
    step = extent / (size - 1)
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    with mesh_path.open("w", encoding="utf-8") as handle:
        vertex_id = 1
        for row in range(size):
            y = half - row * step
            for column in range(size):
                x = -half + column * step
                value = float(pixels[row, column]) / 255.0
                handle.write(f"Vertex {vertex_id} {x:.12g} {y:.12g} 0 {{rgb=({value} {value} {value})}}\n")
                vertex_id += 1

        face_id = 1
        for row in range(size - 1):
            for column in range(size - 1):
                v00 = row * size + column + 1
                v10 = v00 + 1
                v01 = v00 + size
                v11 = v01 + 1
                handle.write(f"Face {face_id} {v00} {v01} {v10}\n")
                face_id += 1
                handle.write(f"Face {face_id} {v10} {v01} {v11}\n")
                face_id += 1


_VERTEX_PATTERN = re.compile(
    r"^Vertex\s+(\d+)\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def _read_output_mesh(path: Path, size: int, extent: float) -> np.ndarray:
    vertices: list[tuple[int, float, float]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = _VERTEX_PATTERN.match(line)
            if match:
                vertices.append((int(match.group(1)), float(match.group(2)), float(match.group(3))))
    expected = size * size
    if len(vertices) != expected:
        raise ValueError(f"{path.name} contains {len(vertices)} vertices; expected {expected}")
    vertices.sort(key=lambda item: item[0])
    ids = [item[0] for item in vertices]
    if ids != list(range(1, expected + 1)):
        raise ValueError(f"{path.name} has non-contiguous vertex ids")
    coords = np.asarray([(item[1], item[2]) for item in vertices], dtype=np.float32)
    coords = coords.reshape(size, size, 2).transpose(2, 0, 1)
    coords = (coords + np.float32(extent / 2.0)) / np.float32(extent)
    if not np.isfinite(coords).all():
        raise ValueError(f"{path.name} produced non-finite coordinates")
    return coords.astype(np.float32, copy=False)


def _chunks(items: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _external_timeout(args: argparse.Namespace, batch_size: int) -> float:
    if args.subprocess_timeout > 0:
        return args.subprocess_timeout
    waves = math.ceil(batch_size / min(args.ot_workers, batch_size))
    return float(args.ot_timeout * waves + 60)


def _process_external_batch(
    tasks: list[dict[str, Any]],
    args: argparse.Namespace,
    batch_number: int,
    attempt: int,
) -> None:
    failure_root = args.output_dir / "external_failures"
    temporary_parent = failure_root if args.keep_external_workdirs else None
    if temporary_parent is not None:
        temporary_parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(
        tempfile.mkdtemp(
            prefix=f"batch_{batch_number:06d}_attempt_{attempt:02d}_",
            dir=temporary_parent,
        )
    )
    input_dir = workdir / "input"
    output_dir = workdir / "output"
    processed_dir = workdir / "processed"
    failed_dir = workdir / "failed"
    for directory in (input_dir, output_dir, processed_dir, failed_dir):
        directory.mkdir(parents=True, exist_ok=True)

    process_error: str | None = None
    return_code: int | None = None
    try:
        for task in tasks:
            task["record"].pop("error", None)
            task["record"].pop("external_workdir", None)
            task["record"]["status"] = "pending"
            size = int(task["record"]["size"])
            _write_image_mesh(
                task["channel_path"],
                input_dir / f"{task['input_stem']}.m",
                size,
                args.mesh_extent,
            )

        command = [
            str(args.ot_executable),
            str(input_dir),
            str(output_dir),
            str(processed_dir),
            str(failed_dir),
            str(min(args.ot_workers, len(tasks))),
            str(args.ot_timeout),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=args.ot_root,
                capture_output=True,
                text=True,
                timeout=_external_timeout(args, len(tasks)),
                check=False,
            )
            return_code = result.returncode
            if result.returncode != 0:
                stderr = (result.stderr or result.stdout or "").strip()
                process_error = f"OT executable exited with code {result.returncode}: {stderr[-2000:]}"
        except subprocess.TimeoutExpired as exc:
            process_error = f"OT subprocess exceeded {_external_timeout(args, len(tasks)):.1f}s"
            if exc.stderr:
                process_error += f": {str(exc.stderr)[-1000:]}"

        for task in tasks:
            record = task["record"]
            output_prefix = task["input_stem"].replace("_org_", "_ot_")
            candidates = sorted(output_dir.glob(f"{output_prefix}*.m"))
            try:
                if len(candidates) != 1:
                    raise RuntimeError(
                        f"expected one output matching {output_prefix}*.m, found {len(candidates)}"
                    )
                mesh = _read_output_mesh(candidates[0], int(record["size"]), args.mesh_extent)
                _atomic_save_npy(task["mesh_path"], mesh)
                record["status"] = "ok"
                record["external_returncode"] = return_code
            except Exception as exc:  # Preserve every failed item in the manifest.
                record["status"] = "failed"
                record["error"] = str(exc)
                if process_error:
                    record["error"] += f"; {process_error}"
    except Exception as exc:
        for task in tasks:
            task["record"]["status"] = "failed"
            task["record"]["error"] = f"external adapter failed: {exc}"
    finally:
        has_failures = any(task["record"]["status"] != "ok" for task in tasks)
        if not (args.keep_external_workdirs and has_failures):
            import shutil

            shutil.rmtree(workdir, ignore_errors=True)
        elif has_failures:
            for task in tasks:
                if task["record"]["status"] != "ok":
                    task["record"]["external_workdir"] = str(workdir)


def _write_manifest(records: list[dict[str, Any]], output_dir: Path) -> Path:
    manifest = output_dir / "manifest.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_dir, prefix="manifest.", suffix=".jsonl.tmp", mode="w", encoding="utf-8", delete=False
    ) as handle:
        temporary = Path(handle.name)
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, manifest)
    return manifest


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _validate_args(args, parser)
    images = _collect_images(args.image_dir)
    splits = _split_images(images, args.seed, args.val_ratio)
    split_counts = {split: list(splits.values()).count(split) for split in ("train", "val")}
    print(
        f"Found {len(images)} source images "
        f"(train={split_counts['train']}, val={split_counts['val']}); backend={args.backend}"
    )

    records, external_tasks = _prepare_assets(images, splits, args)
    if external_tasks:
        batches = list(_chunks(external_tasks, args.ot_batch_size))
        print(f"Running exact OT for {len(external_tasks)} channel samples in {len(batches)} batches")
        for batch_number, batch in enumerate(batches, start=1):
            print(f"OT batch {batch_number}/{len(batches)} ({len(batch)} samples)")
            pending = batch
            for attempt in range(1, args.ot_retries + 2):
                _process_external_batch(pending, args, batch_number, attempt)
                pending = [
                    task for task in pending if task["record"]["status"] != "ok"
                ]
                if not pending:
                    break
                if attempt <= args.ot_retries:
                    print(
                        f"Retrying {len(pending)} failed samples from batch "
                        f"{batch_number} ({attempt}/{args.ot_retries})"
                    )

    manifest = _write_manifest(records, args.output_dir)
    ok_count = sum(record["status"] == "ok" for record in records)
    failed_count = len(records) - ok_count
    print(f"Wrote {manifest}: ok={ok_count}, failed={failed_count}, total={len(records)}")
    if failed_count:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
