#!/usr/bin/env python3
"""Visualize GIR-ASISR x2 results on the 48x48 exact-μ pilot patches.

Production FNO is not required for this demo. LR μ is obtained by bicubic
downsampling of exact HR μ6 so that the EDSR+LIIF μ-domain path can be
exercised end-to-end and decoded back to RGB.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity
from torch import nn

import models
from gir import (
    create_reference_grid,
    project_mu,
    recover_rgb_from_mesh_batch,
    solve_rgb_meshes_from_mu6,
)
from utils import make_coord


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path("/root/Data/GIR_DIV2K_FNO_OT")
DEFAULT_OUT = DEFAULT_DATA / "results" / "gir_asisr_mu_sr_x2"


class IdentityFNO(nn.Module):
    """Placeholder FNO so GIRCodec can be constructed without a trained weight."""

    def forward(self, density: torch.Tensor) -> torch.Tensor:
        batch, height, width, _ = density.shape
        return create_reference_grid(
            batch,
            height,
            width,
            grid_range=(0.0, 1.0),
            device=density.device,
            dtype=density.dtype,
        )


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(torch.mean((pred - target) ** 2).item())
    if mse <= 0:
        return float("inf")
    return -10.0 * math.log10(mse)


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    a = pred.detach().float().cpu().permute(1, 2, 0).numpy()
    b = target.detach().float().cpu().permute(1, 2, 0).numpy()
    return float(
        structural_similarity(
            a, b, data_range=1.0, channel_axis=-1, win_size=7
        )
    )


def to_uint8(rgb: torch.Tensor) -> np.ndarray:
    return (
        rgb.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    )


def save_rgb(path: Path, rgb: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(rgb)).save(path)


def load_rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)


def upsample_preview(rgb: torch.Tensor, factor: int = 8) -> Image.Image:
    array = to_uint8(rgb)
    image = Image.fromarray(array)
    return image.resize(
        (image.width * factor, image.height * factor),
        resample=Image.NEAREST,
    )


def labeled_panel(image: Image.Image, title: str) -> Image.Image:
    pad = 28
    canvas = Image.new("RGB", (image.width, image.height + pad), (245, 245, 245))
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, image.height + 8), title, fill=(20, 20, 20), font=font)
    return canvas


def make_montage(panels: list[tuple[str, torch.Tensor]], path: Path, factor: int = 8) -> None:
    labeled = [labeled_panel(upsample_preview(rgb, factor), title) for title, rgb in panels]
    width = sum(panel.width for panel in labeled) + 8 * (len(labeled) + 1)
    height = max(panel.height for panel in labeled) + 16
    canvas = Image.new("RGB", (width, height), (230, 230, 230))
    x = 8
    for panel in labeled:
        canvas.paste(panel, (x, 8))
        x += panel.width + 8
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def decode_mu6(
    mu6: torch.Tensor,
    channel_means: torch.Tensor,
    *,
    measure_eps: float,
    grid_range: tuple[float, float],
    max_magnitude: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mu6.ndim == 3:
        mu6 = mu6.unsqueeze(0)
    if channel_means.ndim == 1:
        channel_means = channel_means.unsqueeze(0)
    projected = project_mu(mu6, eps=1.0 - max_magnitude)
    meshes = solve_rgb_meshes_from_mu6(
        projected,
        grid_range=grid_range,
        boundary="square",
        project=False,
    )
    reference = create_reference_grid(
        meshes.shape[0],
        meshes.shape[-2],
        meshes.shape[-1],
        grid_range=grid_range,
        device=meshes.device,
        dtype=meshes.dtype,
    )
    rgb = recover_rgb_from_mesh_batch(
        reference,
        meshes,
        channel_means,
        offset=measure_eps,
        clamp=(0.0, 1.0),
    )
    return rgb[0].cpu(), meshes[0].cpu()


def build_model(device: torch.device) -> nn.Module:
    from gir.codec import GIRCodec

    codec = GIRCodec(
        fno=IdentityFNO(),
        measure_eps=1e-6,
        grid_range=(0.0, 1.0),
        freeze_fno=True,
        solver_boundary="square",
    )
    model = models.make(
        {
            "name": "gir-liif",
            "args": {
                "codec": codec,
                "measure_eps": 1e-6,
                "grid_range": [0.0, 1.0],
                "encoder_spec": {
                    "name": "edsr-baseline",
                    "args": {
                        "n_resblocks": 8,
                        "n_feats": 64,
                        "no_upsampling": True,
                        "n_colors": 6,
                    },
                },
                "imnet_spec": {
                    "name": "mlp",
                    "args": {
                        "out_dim": 6,
                        "hidden_list": [256, 256, 256],
                    },
                },
            },
        }
    )
    return model.to(device)


def query_full_mu(model: nn.Module, mu_lr: torch.Tensor, hr_hw: tuple[int, int]) -> torch.Tensor:
    height, width = hr_hw
    coord = make_coord((height, width), flatten=True).unsqueeze(0).to(mu_lr.device)
    cell = torch.ones_like(coord)
    cell[:, :, 0] *= 2 / height
    cell[:, :, 1] *= 2 / width
    model.liif.gen_feat(mu_lr)
    # Reuse device-agnostic query from GIRLIIF when available.
    if hasattr(model, "query_mu"):
        pred = model.query_mu(coord, cell)
    else:
        pred = model.liif.query_rgb(coord, cell)
    return pred.transpose(1, 2).reshape(1, 6, height, width)


def train_mu_sr(
    model: nn.Module,
    samples: list[dict[str, torch.Tensor]],
    *,
    steps: int,
    lr: float,
    sample_q: int,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
    )
    started = time.perf_counter()
    initial = None
    last = None
    for step in range(steps):
        sample = samples[step % len(samples)]
        mu_lr = sample["mu_lr"].unsqueeze(0).to(device)
        mu_hr = sample["mu_hr"].unsqueeze(0).to(device)
        height, width = mu_hr.shape[-2:]
        pixel_count = height * width
        idx = torch.randperm(pixel_count, device=device)[: min(sample_q, pixel_count)]
        coord = make_coord((height, width), flatten=True).to(device)[idx].unsqueeze(0)
        cell = torch.ones_like(coord)
        cell[:, :, 0] *= 2 / height
        cell[:, :, 1] *= 2 / width
        target = mu_hr.flatten(2).transpose(1, 2).index_select(1, idx)
        pred = model.liif(mu_lr, coord, cell)
        loss = F.l1_loss(pred, target)
        magnitude = torch.linalg.vector_norm(pred.reshape(*pred.shape[:-1], 3, 2), dim=-1)
        loss = loss + 0.01 * F.relu(magnitude - 0.99).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        if initial is None:
            initial = value
        last = value
        if step == 0 or (step + 1) % max(1, steps // 10) == 0 or step + 1 == steps:
            print(f"  step {step + 1}/{steps} loss={value:.6f}")
    model.eval()
    return {
        "initial_loss": float(initial),
        "final_loss": float(last),
        "steps": float(steps),
        "seconds": time.perf_counter() - started,
    }


def prepare_sample(stem: Path, scale: int) -> dict[str, torch.Tensor | str]:
    mu_hr = torch.from_numpy(np.load(stem.with_suffix(".npy")).astype(np.float32))
    # stem points to mu6/*.npy; RGB patch lives under patches with same name.
    data_root = stem.parents[3]
    split = stem.parts[-3]
    size = stem.parts[-2]
    rgb_path = data_root / "patches" / split / size / f"{stem.stem}.png"
    rgb = load_rgb(rgb_path)
    height, width = rgb.shape[-2:]
    assert mu_hr.shape == (6, height, width)
    lr_h = height // scale
    lr_w = width // scale
    mu_lr = F.interpolate(
        mu_hr.unsqueeze(0),
        size=(lr_h, lr_w),
        mode="bicubic",
        align_corners=False,
    )[0]
    rgb_lr = F.interpolate(
        rgb.unsqueeze(0),
        size=(lr_h, lr_w),
        mode="bicubic",
        align_corners=False,
    )[0].clamp(0, 1)
    return {
        "name": stem.stem,
        "rgb_hr": rgb,
        "rgb_lr": rgb_lr,
        "mu_hr": mu_hr,
        "mu_lr": mu_lr,
        "means": rgb.mean(dim=(-2, -1)),
    }


def evaluate_one(
    model: nn.Module,
    sample: dict[str, torch.Tensor | str],
    *,
    device: torch.device,
    measure_eps: float,
    grid_range: tuple[float, float],
    max_magnitude: float,
) -> dict[str, object]:
    mu_lr = sample["mu_lr"].unsqueeze(0).to(device)
    with torch.no_grad():
        pred_mu = query_full_mu(model, mu_lr, sample["mu_hr"].shape[-2:])
    pred_rgb, pred_mesh = decode_mu6(
        pred_mu.cpu(),
        sample["means"],
        measure_eps=measure_eps,
        grid_range=grid_range,
        max_magnitude=max_magnitude,
    )
    exact_rgb, _ = decode_mu6(
        sample["mu_hr"],
        sample["means"],
        measure_eps=measure_eps,
        grid_range=grid_range,
        max_magnitude=max_magnitude,
    )
    bicubic = F.interpolate(
        sample["rgb_lr"].unsqueeze(0),
        size=sample["rgb_hr"].shape[-2:],
        mode="bicubic",
        align_corners=False,
    )[0].clamp(0, 1)
    gt = sample["rgb_hr"]
    mu_l1 = float(torch.mean(torch.abs(pred_mu.cpu() - sample["mu_hr"])).item())
    return {
        "pred_rgb": pred_rgb,
        "exact_rgb": exact_rgb,
        "bicubic": bicubic,
        "pred_mu": pred_mu[0].cpu(),
        "pred_mesh": pred_mesh,
        "metrics": {
            "bicubic_psnr": psnr(bicubic, gt),
            "bicubic_ssim": ssim(bicubic, gt),
            "gir_psnr": psnr(pred_rgb, gt),
            "gir_ssim": ssim(pred_rgb, gt),
            "exact_mu_psnr": psnr(exact_rgb, gt),
            "exact_mu_ssim": ssim(exact_rgb, gt),
            "mu_l1": mu_l1,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=800)
    parser.add_argument("--overfit-steps", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sample-q", type=int, default=2304)
    parser.add_argument("--preview-factor", type=int, default=8)
    parser.add_argument("--max-mu-magnitude", type=float, default=0.99)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_root = args.data_root.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_mu = sorted((data_root / "mu6" / "train" / "48").glob("*.npy"))
    valid_mu = sorted((data_root / "mu6" / "valid" / "48").glob("*.npy"))
    if not train_mu or not valid_mu:
        raise FileNotFoundError(f"expected mu6 under {data_root}/mu6/{{train,valid}}/48")

    train_samples = [prepare_sample(path, args.scale) for path in train_mu]
    valid_samples = [prepare_sample(path, args.scale) for path in valid_mu]
    print(
        f"device={device} train={len(train_samples)} valid={len(valid_samples)} "
        f"scale=x{args.scale}"
    )

    measure_eps = 1e-6
    grid_range = (0.0, 1.0)

    # 1) Train on train split only, evaluate generalization on valid[0].
    print("=== train-split GIR-ASISR ===")
    general_model = build_model(device)
    general_train = train_mu_sr(
        general_model,
        train_samples,
        steps=args.train_steps,
        lr=args.lr,
        sample_q=args.sample_q,
        device=device,
    )
    general_eval = evaluate_one(
        general_model,
        valid_samples[0],
        device=device,
        measure_eps=measure_eps,
        grid_range=grid_range,
        max_magnitude=args.max_mu_magnitude,
    )

    # 2) Overfit the first valid sample to show the μ-SR decode capacity.
    print("=== valid-sample overfit GIR-ASISR ===")
    overfit_model = build_model(device)
    overfit_train = train_mu_sr(
        overfit_model,
        [valid_samples[0]],
        steps=args.overfit_steps,
        lr=args.lr,
        sample_q=args.sample_q,
        device=device,
    )
    overfit_eval = evaluate_one(
        overfit_model,
        valid_samples[0],
        device=device,
        measure_eps=measure_eps,
        grid_range=grid_range,
        max_magnitude=args.max_mu_magnitude,
    )

    sample = valid_samples[0]
    name = sample["name"]
    save_rgb(out_dir / f"{name}_lr.png", sample["rgb_lr"])
    save_rgb(out_dir / f"{name}_gt.png", sample["rgb_hr"])
    save_rgb(out_dir / f"{name}_bicubic_x{args.scale}.png", general_eval["bicubic"])
    save_rgb(out_dir / f"{name}_gir_train_only_x{args.scale}.png", general_eval["pred_rgb"])
    save_rgb(out_dir / f"{name}_gir_test_overfit_x{args.scale}.png", overfit_eval["pred_rgb"])
    save_rgb(out_dir / f"{name}_exact_mu_decode.png", overfit_eval["exact_rgb"])
    np.save(out_dir / f"{name}_general_mu6.npy", general_eval["pred_mu"].numpy())
    np.save(out_dir / f"{name}_overfit_mu6.npy", overfit_eval["pred_mu"].numpy())
    np.save(out_dir / f"{name}_general_mesh.npy", general_eval["pred_mesh"].numpy())
    np.save(out_dir / f"{name}_overfit_mesh.npy", overfit_eval["pred_mesh"].numpy())

    montage_path = out_dir / f"{name}_comparison_x{args.scale}.png"
    make_montage(
        [
            (f"LR {sample['rgb_lr'].shape[-2]}x nearest", sample["rgb_lr"]),
            (f"Bicubic x{args.scale}", general_eval["bicubic"]),
            ("GIR train-only", general_eval["pred_rgb"]),
            ("GIR test overfit", overfit_eval["pred_rgb"]),
            ("Exact mu decode", overfit_eval["exact_rgb"]),
            (f"GT {sample['rgb_hr'].shape[-2]}x", sample["rgb_hr"]),
        ],
        montage_path,
        factor=args.preview_factor,
    )

    torch.save(
        {
            "model_state_dict": general_model.state_dict(),
            "note": "trained only on pilot train mu6",
        },
        out_dir / "gir_asisr_train_only.pt",
    )
    torch.save(
        {
            "model_state_dict": overfit_model.state_dict(),
            "note": "overfit on first valid sample; capacity check only",
        },
        out_dir / "gir_asisr_test_overfit.pt",
    )

    report = {
        "sample": name,
        "device": str(device),
        "scale": args.scale,
        "representation": (
            "exact HR mu6 bicubically downsampled to LR mu6; "
            "RGB decode via square-boundary Beltrami solver"
        ),
        "train_mu_samples": len(train_samples),
        "generalization": {
            "training": general_train,
            "metrics": general_eval["metrics"],
        },
        "overfit": {
            "training": overfit_train,
            "metrics": overfit_eval["metrics"],
        },
        "montage": str(montage_path),
    }
    metrics_path = out_dir / f"{name}_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    readme = out_dir / "README_zh.md"
    g = general_eval["metrics"]
    o = overfit_eval["metrics"]
    readme.write_text(
        "\n".join(
            [
                "# GIR-ASISR ×2 测试图可视化（精确 μ + EDSR/LIIF）",
                "",
                f"- 对比图：`{montage_path}`",
                f"- 测试样本：`{name}`",
                f"- 输出尺寸：`{sample['rgb_lr'].shape[-2]}×{sample['rgb_lr'].shape[-1]} → "
                f"{sample['rgb_hr'].shape[-2]}×{sample['rgb_hr'].shape[-1]}`",
                "",
                "## 指标",
                "",
                f"- Bicubic：PSNR {g['bicubic_psnr']:.4f} dB，SSIM {g['bicubic_ssim']:.6f}",
                f"- 仅训练 split 的 GIR-ASISR：PSNR {g['gir_psnr']:.4f} dB，SSIM {g['gir_ssim']:.6f}，"
                f"μ L1 {g['mu_l1']:.6f}",
                f"- 测试图单图过拟合 GIR-ASISR：PSNR {o['gir_psnr']:.4f} dB，SSIM {o['gir_ssim']:.6f}，"
                f"μ L1 {o['mu_l1']:.6f}",
                f"- 精确 μ 直接解码上限：PSNR {o['exact_mu_psnr']:.4f} dB，SSIM {o['exact_mu_ssim']:.6f}",
                "",
                "## 说明",
                "",
                "1. 当前完整 DIV2K FNO 尚未训练完成，本演示不依赖短训 pilot FNO。",
                "2. LR μ 由精确 HR μ6 bicubic 下采样得到，用于验证 "
                "`6通道μ → EDSR+LIIF → HR μ → Beltrami求解 → RGB`。",
                "3. “仅训练 split”只使用 `mu6/train/48`，反映极小数据下的泛化。",
                "4. “测试图单图过拟合”使用了测试目标，只是链路与容量检查，不能当作正式测试指标。",
                "5. 正式结果仍需完整 FNO：LR RGB → FNO → LR μ，再训练完整 DIV2K GIR-LIIF。",
                "",
            ]
        )
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {montage_path}")
    print(f"wrote {readme}")


if __name__ == "__main__":
    main()
