#!/usr/bin/env python3
"""Run a reproducible exact-mu EDSR-LIIF x2 visual integration demo.

This demo intentionally bypasses the not-yet-production-ready FNO: it loads
exact-OT mu6 targets, bicubically downsamples them to an LR mu grid, applies
the non-Rot-E EDSR + LIIF model, then solves the predicted HR mu back to RGB.
It produces both a train-split-only result and a clearly labelled test-image
overfit result so engineering connectivity is not confused with generalization.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import torch
import torch.nn.functional as F
from torch import nn


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import models  # noqa: E402
from gir import (  # noqa: E402
    create_reference_grid,
    project_mu,
    recover_rgb_from_mesh_batch,
    solve_rgb_meshes_from_mu6,
)
from utils import make_coord  # noqa: E402


DEFAULT_DATA_ROOT = Path("/root/Data/GIR_DIV2K_FNO_OT")
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_ROOT / "results" / "gir_asisr_demo_x2"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample", default="valid_0801_p000_s048")
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--general-steps", type=int, default=1200)
    parser.add_argument("--overfit-steps", type=int, default=1200)
    parser.add_argument("--query-count", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=200)
    return parser


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_spec() -> dict[str, Any]:
    return {
        "name": "liif_old",
        "args": {
            "encoder_spec": {
                "name": "edsr-baseline",
                "args": {
                    "n_colors": 6,
                    "n_resblocks": 4,
                    "n_feats": 32,
                    "res_scale": 1,
                    "no_upsampling": True,
                },
            },
            "imnet_spec": {
                "name": "mlp",
                "args": {
                    "out_dim": 6,
                    "hidden_list": [64, 64],
                },
            },
            "local_ensemble": True,
            "feat_unfold": True,
            "cell_decode": True,
        },
    }


def load_mu6(paths: Iterable[Path], device: torch.device) -> torch.Tensor:
    values = []
    for path in paths:
        array = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if array.ndim != 3 or array.shape[0] != 6:
            raise ValueError(f"expected mu6 (6,H,W), got {array.shape}: {path}")
        if not np.isfinite(array).all():
            raise ValueError(f"non-finite mu6: {path}")
        values.append(torch.from_numpy(np.ascontiguousarray(array)))
    if not values:
        raise ValueError("no mu6 inputs were supplied")
    return torch.stack(values).to(device)


def make_lr_mu(hr_mu: torch.Tensor, scale: int) -> torch.Tensor:
    height, width = hr_mu.shape[-2:]
    if height % scale or width % scale:
        raise ValueError("HR mu dimensions must be divisible by scale")
    return F.interpolate(
        hr_mu,
        size=(height // scale, width // scale),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )


def query_grid(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    coord = make_coord((height, width)).to(device)
    cell = torch.ones_like(coord)
    cell[:, 0] *= 2 / height
    cell[:, 1] *= 2 / width
    return (
        coord.unsqueeze(0).expand(batch_size, -1, -1),
        cell.unsqueeze(0).expand(batch_size, -1, -1),
    )


def flatten_mu(mu6: torch.Tensor) -> torch.Tensor:
    return mu6.flatten(2).transpose(1, 2)


def train_model(
    hr_mu: torch.Tensor,
    scale: int,
    steps: int,
    query_count: int,
    learning_rate: float,
    seed: int,
    log_every: int,
    label: str,
) -> tuple[nn.Module, dict[str, float]]:
    set_seed(seed)
    device = hr_mu.device
    lr_mu = make_lr_mu(hr_mu, scale)
    target = flatten_mu(hr_mu)
    coord, cell = query_grid(
        hr_mu.shape[0], hr_mu.shape[-2], hr_mu.shape[-1], device
    )
    model = models.make(model_spec()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(steps, 1), eta_min=learning_rate * 0.05
    )
    pixel_count = target.shape[1]
    sample_count = min(query_count, pixel_count)
    initial_loss = math.nan
    started_at = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        indices = torch.randperm(pixel_count, device=device)[:sample_count]
        prediction = model(
            lr_mu,
            coord.index_select(1, indices),
            cell.index_select(1, indices),
        )
        selected_target = target.index_select(1, indices)
        l1 = F.l1_loss(prediction, selected_target)
        pairs = prediction.reshape(*prediction.shape[:-1], 3, 2)
        magnitude = torch.linalg.vector_norm(pairs, dim=-1)
        magnitude_penalty = F.relu(magnitude - 0.99).mean()
        loss = l1 + 0.01 * magnitude_penalty
        if step == 1:
            initial_loss = float(l1.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == steps):
            print(
                f"{label}: step={step}/{steps} "
                f"mu_l1={float(l1.detach()):.6f} "
                f"max_mu={float(magnitude.max().detach()):.6f}"
            )

    model.eval()
    with torch.no_grad():
        full_prediction = model(lr_mu, coord, cell)
        final_l1 = float(F.l1_loss(full_prediction, target))
    return model, {
        "initial_sampled_mu_l1": initial_loss,
        "final_full_mu_l1": final_l1,
        "train_seconds": time.perf_counter() - started_at,
        "steps": steps,
        "samples": int(hr_mu.shape[0]),
    }


def predict_mu(
    model: nn.Module,
    hr_mu: torch.Tensor,
    scale: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    lr_mu = make_lr_mu(hr_mu, scale)
    coord, cell = query_grid(
        hr_mu.shape[0], hr_mu.shape[-2], hr_mu.shape[-1], hr_mu.device
    )
    with torch.no_grad():
        points = model(lr_mu, coord, cell)
    raw = points.transpose(1, 2).reshape_as(hr_mu)
    pairs = raw.reshape(raw.shape[0], 3, 2, *raw.shape[-2:])
    magnitude = torch.linalg.vector_norm(pairs, dim=2)
    safe = project_mu(raw, eps=0.01)
    return safe, {
        "mu_l1": float(F.l1_loss(safe, hr_mu)),
        "raw_max_mu": float(magnitude.max()),
        "raw_invalid_mu_fraction": float((magnitude >= 1).float().mean()),
    }


def tensor_from_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).to(device)


def decode_mu(
    mu6: torch.Tensor,
    channel_means: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, _, height, width = mu6.shape
    meshes = solve_rgb_meshes_from_mu6(
        mu6,
        grid_range=(-5.0, 5.0),
        boundary="square",
        project=False,
    )
    reference = create_reference_grid(
        batch,
        height,
        width,
        grid_range=(-5.0, 5.0),
        device=meshes.device,
        dtype=meshes.dtype,
    )
    rgb = recover_rgb_from_mesh_batch(
        reference,
        meshes,
        channel_means,
        offset=1e-6,
        clamp=(0.0, 1.0),
    )
    return rgb, meshes


def image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    mse = float(torch.square(prediction - target).mean())
    psnr = float("inf") if mse == 0 else -10 * math.log10(mse)
    pred_np = prediction[0].detach().cpu().permute(1, 2, 0).numpy()
    target_np = target[0].detach().cpu().permute(1, 2, 0).numpy()
    ssim = float(
        structural_similarity(
            pred_np,
            target_np,
            data_range=1.0,
            channel_axis=-1,
        )
    )
    return {"mse": mse, "psnr": psnr, "ssim": ssim}


def save_tensor_image(value: torch.Tensor, path: Path) -> None:
    array = (
        value[0]
        .detach()
        .clamp(0, 1)
        .mul(255)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    Image.fromarray(array).save(path)


def make_rgb_baselines(
    target: torch.Tensor,
    scale: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    lr = F.interpolate(
        target,
        scale_factor=1 / scale,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    bicubic = F.interpolate(
        lr,
        size=target.shape[-2:],
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0, 1)
    return lr, bicubic


def make_montage(entries: list[tuple[str, Path]], output: Path) -> None:
    tile_size = 192
    label_height = 24
    columns = 3
    rows = math.ceil(len(entries) / columns)
    canvas = Image.new(
        "RGB",
        (columns * tile_size, rows * (tile_size + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (label, path) in enumerate(entries):
        with Image.open(path) as image:
            tile = image.convert("RGB").resize(
                (tile_size, tile_size), Image.Resampling.NEAREST
            )
        column = index % columns
        row = index // columns
        x = column * tile_size
        y = row * (tile_size + label_height)
        canvas.paste(tile, (x, y))
        draw.text((x + 5, y + tile_size + 5), label, fill="black")
    canvas.save(output)


def checkpoint_payload(
    model: nn.Module,
    training: dict[str, float],
    mode: str,
    sample: str,
) -> dict[str, Any]:
    return {
        "model_spec": model_spec(),
        "model_state_dict": model.state_dict(),
        "training": training,
        "mode": mode,
        "sample": sample,
        "representation": "exact HR mu6 bicubically downsampled to LR mu6",
    }


def write_report(path: Path, result: dict[str, Any]) -> None:
    general = result["generalization"]
    overfit = result["overfit"]
    bicubic = result["bicubic"]
    exact = result["exact_mu_decode"]
    text = f"""# GIR-ASISR ×2 测试图可视化报告

## 结果文件

- 对比图：`{result['montage']}`
- 测试样本：`{result['sample']}`
- 输出尺寸：`{result['lr_size']}×{result['lr_size']} → {result['hr_size']}×{result['hr_size']}`

## 指标

- Bicubic：PSNR {bicubic['psnr']:.4f} dB，SSIM {bicubic['ssim']:.6f}
- 仅训练 split 的 GIR-ASISR：PSNR {general['rgb']['psnr']:.4f} dB，SSIM {general['rgb']['ssim']:.6f}，μ L1 {general['mu']['mu_l1']:.6f}
- 测试图单图过拟合 GIR-ASISR：PSNR {overfit['rgb']['psnr']:.4f} dB，SSIM {overfit['rgb']['ssim']:.6f}，μ L1 {overfit['mu']['mu_l1']:.6f}
- 精确 μ 直接解码上限：PSNR {exact['psnr']:.4f} dB，SSIM {exact['ssim']:.6f}

## 重要说明

1. 当前生产 FNO 尚未训练完成，本演示不使用短训 pilot FNO。
2. LR μ 是由精确 HR μ bicubic 下采样得到，用于验证“6 通道 μ → EDSR+LIIF → HR μ → RGB”的连接。
3. “仅训练 split”模型只使用 `mu6/train/{result['hr_size']}` 中的样本，可观察当前极小数据下的泛化结果。
4. “测试图单图过拟合”使用了测试目标，只是链路和容量检查，不能作为正式测试指标。
5. 正式结果仍需完整训练 FNO，并使用 LR RGB 经 FNO 生成 LR μ，再训练完整 DIV2K GIR-LIIF。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    if args.size < 4 or args.scale < 2 or args.size % args.scale:
        raise ValueError("size must be >=4 and divisible by scale>=2")
    if args.general_steps < 1 or args.overfit_steps < 1:
        raise ValueError("training steps must be positive")
    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print(f"device={device}, output={output_dir}")

    train_paths = sorted((data_root / "mu6" / "train" / str(args.size)).glob("*.npy"))
    test_mu_path = (
        data_root / "mu6" / "valid" / str(args.size) / f"{args.sample}.npy"
    )
    test_image_path = (
        data_root / "patches" / "valid" / str(args.size) / f"{args.sample}.png"
    )
    if not test_mu_path.is_file() or not test_image_path.is_file():
        raise FileNotFoundError(f"missing test mu/image for {args.sample}")

    train_mu = load_mu6(train_paths, device)
    test_mu = load_mu6([test_mu_path], device)
    target_rgb = tensor_from_image(test_image_path, device)
    lr_rgb, bicubic_rgb = make_rgb_baselines(target_rgb, args.scale)

    general_model, general_training = train_model(
        train_mu,
        args.scale,
        args.general_steps,
        args.query_count,
        args.learning_rate,
        args.seed,
        args.log_every,
        "train-only",
    )
    general_mu, general_mu_metrics = predict_mu(
        general_model, test_mu, args.scale
    )
    general_rgb, general_mesh = decode_mu(
        general_mu, lr_rgb.mean(dim=(-2, -1))
    )

    overfit_model, overfit_training = train_model(
        test_mu,
        args.scale,
        args.overfit_steps,
        args.query_count,
        args.learning_rate,
        args.seed + 1,
        args.log_every,
        "test-overfit",
    )
    overfit_mu, overfit_mu_metrics = predict_mu(
        overfit_model, test_mu, args.scale
    )
    overfit_rgb, overfit_mesh = decode_mu(
        overfit_mu, lr_rgb.mean(dim=(-2, -1))
    )

    exact_mu = project_mu(test_mu, eps=1e-4)
    exact_rgb, exact_mesh = decode_mu(
        exact_mu, target_rgb.mean(dim=(-2, -1))
    )

    paths = {
        "lr": output_dir / f"{args.sample}_lr_{args.size // args.scale}.png",
        "bicubic": output_dir / f"{args.sample}_bicubic_x{args.scale}.png",
        "general": output_dir / f"{args.sample}_gir_train_only_x{args.scale}.png",
        "overfit": output_dir / f"{args.sample}_gir_test_overfit_x{args.scale}.png",
        "exact": output_dir / f"{args.sample}_exact_mu_decode.png",
        "target": output_dir / f"{args.sample}_gt.png",
        "montage": output_dir / f"{args.sample}_comparison_x{args.scale}.png",
    }
    for value, key in (
        (lr_rgb, "lr"),
        (bicubic_rgb, "bicubic"),
        (general_rgb, "general"),
        (overfit_rgb, "overfit"),
        (exact_rgb, "exact"),
        (target_rgb, "target"),
    ):
        save_tensor_image(value, paths[key])
    make_montage(
        [
            (f"LR {args.size // args.scale}x nearest", paths["lr"]),
            (f"Bicubic x{args.scale}", paths["bicubic"]),
            ("GIR train-only", paths["general"]),
            ("GIR test overfit", paths["overfit"]),
            ("Exact mu decode", paths["exact"]),
            (f"GT {args.size}x", paths["target"]),
        ],
        paths["montage"],
    )

    torch.save(
        checkpoint_payload(
            general_model, general_training, "train_split_only", args.sample
        ),
        output_dir / "gir_asisr_train_only.pt",
    )
    torch.save(
        checkpoint_payload(
            overfit_model, overfit_training, "test_image_overfit", args.sample
        ),
        output_dir / "gir_asisr_test_overfit.pt",
    )
    np.save(output_dir / f"{args.sample}_general_mu6.npy", general_mu[0].cpu().numpy())
    np.save(output_dir / f"{args.sample}_overfit_mu6.npy", overfit_mu[0].cpu().numpy())
    np.save(output_dir / f"{args.sample}_general_mesh.npy", general_mesh[0].cpu().numpy())
    np.save(output_dir / f"{args.sample}_overfit_mesh.npy", overfit_mesh[0].cpu().numpy())
    np.save(output_dir / f"{args.sample}_exact_mesh.npy", exact_mesh[0].cpu().numpy())

    result: dict[str, Any] = {
        "sample": args.sample,
        "device": str(device),
        "scale": args.scale,
        "lr_size": args.size // args.scale,
        "hr_size": args.size,
        "train_mu_samples": len(train_paths),
        "representation": "exact HR mu6 bicubically downsampled to LR mu6",
        "bicubic": image_metrics(bicubic_rgb, target_rgb),
        "generalization": {
            "training": general_training,
            "mu": general_mu_metrics,
            "rgb": image_metrics(general_rgb, target_rgb),
        },
        "overfit": {
            "training": overfit_training,
            "mu": overfit_mu_metrics,
            "rgb": image_metrics(overfit_rgb, target_rgb),
        },
        "exact_mu_decode": image_metrics(exact_rgb, target_rgb),
        "montage": str(paths["montage"]),
    }
    metrics_path = output_dir / f"{args.sample}_metrics.json"
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(output_dir / "README_zh.md", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
