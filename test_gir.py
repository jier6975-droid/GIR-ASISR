"""Evaluate a GIR-LIIF checkpoint through mu projection and RGB decoding."""

import argparse
import inspect
import os
import time

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
import utils
from datasets.gir_wrappers import gir_collate_fn


def resolve_device(name=None):
    if name is None or name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name.isdigit():
        name = 'cuda:' + name
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    return device


def _supported_kwargs(callable_obj, kwargs):
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return kwargs
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items()
            if key in signature.parameters}


def batched_predict_mu(model, inp, coord, cell, query_batch_size=None):
    with torch.no_grad():
        model.gen_feat(inp)
        if query_batch_size is None:
            return model.query_mu(coord, cell)
        predictions = []
        for start in range(0, coord.shape[1], query_batch_size):
            end = min(start + query_batch_size, coord.shape[1])
            predictions.append(model.query_mu(
                coord[:, start:end], cell[:, start:end]))
        return torch.cat(predictions, dim=1)


def _find_helper(module, names):
    for name in names:
        helper = getattr(module, name, None)
        if helper is not None:
            return helper
    return None


def project_mu6(mu6, max_magnitude=0.99):
    """Use GIR's complex-channel helpers when exposed by gir.beltrami."""
    try:
        from gir import beltrami
    except ImportError as exc:
        raise ImportError('gir.beltrami is required for mu projection') from exc

    project = beltrami.project_mu
    to_complex = _find_helper(beltrami, (
        'channels_to_mu', 'channels_to_complex',
        'unpack_mu_channels', 'unpack_mu6'))
    to_channels = _find_helper(beltrami, (
        'mu_to_channels', 'complex_to_channels',
        'pack_mu_channels', 'pack_mu6'))

    value = to_complex(mu6) if to_complex is not None else mu6
    project_kwargs = {
        'max_norm': max_magnitude,
        'max_magnitude': max_magnitude,
        'eps': 1.0 - max_magnitude,
    }
    projected = project(
        value, **_supported_kwargs(project, project_kwargs))
    if to_complex is not None:
        if to_channels is None:
            raise AttributeError(
                'gir.beltrami exposes channels-to-mu but no inverse helper')
        projected = to_channels(projected)
    if projected.shape != mu6.shape:
        raise ValueError(
            'projected mu shape {} does not match {}'.format(
                tuple(projected.shape), tuple(mu6.shape)))
    return projected


def _sample_count(batch):
    if 'gt_img' in batch:
        value = batch['gt_img']
        return len(value) if isinstance(value, list) else value.shape[0]
    return batch['inp'].shape[0]


def iter_batch_samples(batch):
    for index in range(_sample_count(batch)):
        yield {key: value[index] for key, value in batch.items()}


def _target_image(sample):
    if 'gt_img' in sample:
        return sample['gt_img']
    if 'gt' not in sample:
        raise KeyError('test sample contains neither gt_img nor gt')
    inp = sample['inp']
    scale = sample['scale']
    height = round(inp.shape[-2] * float(scale[0]))
    width = round(inp.shape[-1] * float(scale[1]))
    gt = sample['gt']
    if gt.shape[0] != height * width:
        raise ValueError('flattened paired GT size does not match scale')
    return gt.reshape(height, width, 3).permute(2, 0, 1).contiguous()


def _parse_decode_output(decoded):
    if torch.is_tensor(decoded):
        return decoded, None
    if isinstance(decoded, dict):
        rgb = None
        for key in ('rgb', 'image', 'reconstruction'):
            if key in decoded:
                rgb = decoded[key]
                break
        if rgb is None:
            raise KeyError('decode_mu dict output has no RGB/image entry')
        return rgb, decoded
    if isinstance(decoded, (tuple, list)) and decoded:
        return decoded[0], decoded[1] if len(decoded) > 1 else None
    raise TypeError('unsupported decode_mu return type')


def _extract_mesh(aux, codec):
    if isinstance(aux, dict):
        for key in ('mesh', 'meshes', 'pred_mesh', 'decoded_mesh'):
            if key in aux:
                return aux[key]
    if torch.is_tensor(aux) or isinstance(aux, np.ndarray):
        return aux
    for key in ('last_decoded_mesh', 'decoded_mesh'):
        mesh = getattr(codec, key, None)
        if mesh is not None:
            return mesh
    return None


def solve_output_mesh(mu6, codec, max_magnitude):
    """Recover the three RGB meshes when decode_mu only returns RGB."""
    try:
        from gir.solver import solve_rgb_meshes_from_mu6
    except ImportError as exc:
        raise ImportError('gir.solver is required to save decoded meshes') from exc
    projection_eps = float(getattr(
        codec, 'projection_eps', 1.0 - max_magnitude))
    return solve_rgb_meshes_from_mu6(
        mu6,
        grid_range=getattr(codec, 'grid_range', (-5.0, 5.0)),
        boundary=getattr(codec, 'solver_boundary', 'square'),
        project=False,
        eps=projection_eps,
    )


def _save_rgb(path, rgb):
    array = rgb.detach().clamp(0, 1).mul(255).round().byte()
    array = array.permute(1, 2, 0).cpu().numpy()
    Image.fromarray(array).save(path)


def _as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def invalid_grid_fraction(reference, meshes):
    """Return the fraction of triangles that fold or become degenerate."""
    if meshes.ndim == 4:
        meshes = meshes[:, None]
    if reference.ndim == 4:
        reference = reference[:, None].expand(
            -1, meshes.shape[1], -1, -1, -1)
    batch, channels, _, height, width = meshes.shape
    source = reference.reshape(batch * channels, 2, height, width)
    target = meshes.reshape(batch * channels, 2, height, width)

    def signed_areas(grid):
        p00 = grid[:, :, :-1, :-1]
        p10 = grid[:, :, :-1, 1:]
        p01 = grid[:, :, 1:, :-1]
        p11 = grid[:, :, 1:, 1:]

        def cross(a, b, c):
            ab, ac = b - a, c - a
            return ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]

        return torch.stack((
            cross(p00, p10, p01),
            cross(p11, p01, p10),
        ), dim=1)

    source_area = signed_areas(source)
    target_area = signed_areas(target)
    threshold = torch.finfo(target_area.dtype).eps
    invalid = (
        source_area * target_area <= 0
    ) | (target_area.abs() <= threshold)
    return float(invalid.float().mean())


def _ssim_tensor(prediction, target):
    if prediction.shape != target.shape or prediction.shape[0] != 1:
        raise ValueError('SSIM expects equal single-image batches')
    pred = prediction[0].detach().float().cpu()
    truth = target[0].detach().float().cpu()
    height, width = pred.shape[-2:]
    window = min(7, height, width)
    if window % 2 == 0:
        window -= 1
    if window < 3:
        raise ValueError('SSIM requires spatial dimensions of at least 3')
    pred = pred.permute(1, 2, 0).numpy()
    truth = truth.permute(1, 2, 0).numpy()
    channel_axis = -1 if pred.shape[-1] > 1 else None
    if channel_axis is None:
        pred = pred[..., 0]
        truth = truth[..., 0]
    return structural_similarity(
        pred,
        truth,
        data_range=1.0,
        channel_axis=channel_axis,
        win_size=window,
    )


def metric_pair(prediction, target, eval_type):
    if eval_type is None:
        return (
            utils.calc_psnr(prediction, target),
            _ssim_tensor(prediction, target),
        )
    if eval_type.startswith('div2k-'):
        scale = int(eval_type.split('-', 1)[1])
        shave = scale + 6
        cropped_prediction = prediction[..., shave:-shave, shave:-shave]
        cropped_target = target[..., shave:-shave, shave:-shave]
        return (
            utils.calc_psnr(
                prediction, target, dataset='div2k', scale=scale),
            _ssim_tensor(cropped_prediction, cropped_target),
        )
    if eval_type.startswith('benchmark-'):
        scale = int(eval_type.split('-', 1)[1])
        if prediction.shape[1] > 1:
            coefficients = prediction.new_tensor(
                [65.738, 129.057, 25.064]).view(1, 3, 1, 1) / 256
            prediction = prediction.mul(coefficients).sum(
                dim=1, keepdim=True)
            target = target.mul(coefficients).sum(
                dim=1, keepdim=True)
        cropped_prediction = prediction[
            ..., scale:-scale, scale:-scale]
        cropped_target = target[..., scale:-scale, scale:-scale]
        return (
            utils.calc_psnr(
                cropped_prediction, cropped_target),
            _ssim_tensor(cropped_prediction, cropped_target),
        )
    raise ValueError('unsupported eval_type: {}'.format(eval_type))


def evaluate(config, model, device, output_dir=None,
             save_rgb=False, save_mu=False, save_mesh=False):
    spec = config['test_dataset']
    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
    loader = DataLoader(
        dataset,
        batch_size=spec.get('batch_size', 1),
        shuffle=False,
        num_workers=spec.get('num_workers', 4),
        pin_memory=(device.type == 'cuda'),
        collate_fn=gir_collate_fn,
    )
    if output_dir and (save_rgb or save_mu or save_mesh):
        os.makedirs(output_dir, exist_ok=True)

    model.eval()
    psnr_values = []
    ssim_values = []
    mu_l1_values = []
    invalid_mu_values = []
    invalid_grid_values = []
    roundtrip_mse_values = []
    true_mass_psnr_values = []
    mass_mean_l1_values = []
    elapsed_values = []
    image_index = 0
    query_batch_size = config.get('eval_bsize')
    max_magnitude = float(config.get('max_mu_magnitude', 0.99))
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    for batch in tqdm(loader, desc='test'):
        for sample in iter_batch_samples(batch):
            started_at = time.perf_counter()
            inp = sample['inp'].unsqueeze(0).to(device)
            target = _target_image(sample).unsqueeze(0).to(device)
            coord = sample['coord'].unsqueeze(0).to(device)
            cell = sample['cell'].unsqueeze(0).to(device)
            height, width = target.shape[-2:]
            if coord.shape[1] != height * width:
                raise ValueError(
                    'test_gir requires all HR coordinates, not sampled points')

            pred_points = batched_predict_mu(
                model, inp, coord, cell, query_batch_size)
            raw_mu6 = pred_points.transpose(1, 2).reshape(
                1, 6, height, width)
            raw_pairs = raw_mu6.reshape(1, 3, 2, height, width)
            raw_magnitude = torch.linalg.vector_norm(raw_pairs, dim=2)
            invalid_mu_values.append(float(
                (raw_magnitude >= 1).float().mean()))
            mu6 = project_mu6(raw_mu6, max_magnitude=max_magnitude)

            target_mu, target_metadata = model.encode_target_rgb(target)
            target_mu = project_mu6(
                target_mu, max_magnitude=max_magnitude)
            mu_l1_values.append(float(
                torch.abs(mu6 - target_mu).mean()))

            channel_mean = inp.mean(dim=(-2, -1))
            decoded = model.decode_full_mu(
                mu6,
                metadata=model._last_encode_metadata,
                return_aux=True,
                channel_means=channel_mean,
                return_mesh=True,
            )
            prediction, decode_aux = _parse_decode_output(decoded)
            if prediction.ndim == 3:
                prediction = prediction.unsqueeze(0)
            if prediction.shape != target.shape:
                raise ValueError(
                    'decoded RGB shape {} does not match target {}'.format(
                        tuple(prediction.shape), tuple(target.shape)))
            prediction = prediction.clamp(0, 1)
            psnr, ssim = metric_pair(
                prediction, target, config.get('eval_type'))
            psnr_values.append(float(psnr))
            ssim_values.append(float(ssim))

            mesh = _extract_mesh(decode_aux, model.codec)
            if mesh is None:
                mesh = solve_output_mesh(
                    mu6, model.codec, max_magnitude)
            from gir import create_reference_grid
            from gir.recovery import recover_rgb_from_mesh_batch
            reference = create_reference_grid(
                1,
                height,
                width,
                grid_range=getattr(
                    model.codec, 'grid_range', (-5.0, 5.0)),
                device=mesh.device,
                dtype=mesh.dtype,
            )
            invalid_grid_values.append(
                invalid_grid_fraction(reference, mesh))

            true_means = target.mean(dim=(-2, -1))
            mass_mean_l1_values.append(float(
                torch.abs(channel_mean - true_means).mean()))
            true_mass_prediction = recover_rgb_from_mesh_batch(
                reference,
                mesh,
                true_means,
                offset=getattr(model.codec, 'measure_eps', 1e-6),
                clamp=(0.0, 1.0),
            )
            true_mass_psnr, _ = metric_pair(
                true_mass_prediction, target, config.get('eval_type'))
            true_mass_psnr_values.append(float(true_mass_psnr))

            roundtrip = recover_rgb_from_mesh_batch(
                target_metadata['reference_grid'],
                target_metadata['meshes'],
                target_metadata['channel_means'],
                offset=target_metadata['offset'],
                clamp=(0.0, 1.0),
            )
            roundtrip_mse_values.append(float(
                torch.square(roundtrip - target).mean()))
            elapsed_values.append(time.perf_counter() - started_at)

            image_index += 1
            stem = '{:04d}'.format(image_index)
            if save_rgb:
                _save_rgb(os.path.join(output_dir, stem + '_rgb.png'),
                          prediction[0])
            if save_mu:
                np.save(
                    os.path.join(output_dir, stem + '_mu.npy'),
                    _as_numpy(mu6[0]))
            if save_mesh:
                np.save(
                    os.path.join(output_dir, stem + '_mesh.npy'),
                    _as_numpy(mesh))

    if not psnr_values:
        raise RuntimeError('empty test dataset')
    result = {
        'psnr': sum(psnr_values) / len(psnr_values),
        'ssim': sum(ssim_values) / len(ssim_values),
        'mu_l1': sum(mu_l1_values) / len(mu_l1_values),
        'roundtrip_mse': (
            sum(roundtrip_mse_values) / len(roundtrip_mse_values)),
        'invalid_mu_fraction': (
            sum(invalid_mu_values) / len(invalid_mu_values)),
        'invalid_grid_fraction': (
            sum(invalid_grid_values) / len(invalid_grid_values)),
        'estimated_mass_mean_l1': (
            sum(mass_mean_l1_values) / len(mass_mean_l1_values)),
        'true_mass_psnr': (
            sum(true_mass_psnr_values) / len(true_mass_psnr_values)),
        'seconds_per_image': sum(elapsed_values) / len(elapsed_values),
        'peak_cuda_memory_mb': (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == 'cuda' else 0.0
        ),
        'count': len(psnr_values),
    }
    print(
        'PSNR={psnr:.4f}, SSIM={ssim:.6f}, mu_L1={mu_l1:.6f}, '
        'images={count}'.format(**result))
    return result


def main(config, args):
    device = resolve_device(args.device)
    checkpoint_path = args.model or config.get('checkpoint')
    if checkpoint_path is None:
        raise ValueError(
            'No GIR-LIIF checkpoint configured; pass --model explicitly.')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_spec = checkpoint['model']
    model = models.make(model_spec, load_sd=True).to(device)

    output_dir = args.output_dir or config.get('output_dir', './gir-results')
    save_config = config.get('save', {})
    evaluate(
        config, model, device, output_dir=output_dir,
        save_rgb=args.save_rgb or save_config.get('rgb', False),
        save_mu=args.save_mu or save_config.get('mu', False),
        save_mesh=args.save_mesh or save_config.get('mesh', False),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config', default='configs/test/test-div2k-4-gir.yaml')
    parser.add_argument('--model')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output-dir')
    parser.add_argument('--save-rgb', action='store_true')
    parser.add_argument('--save-mu', action='store_true')
    parser.add_argument('--save-mesh', action='store_true')
    cli_args = parser.parse_args()
    with open(cli_args.config, 'r') as config_file:
        loaded_config = yaml.safe_load(config_file)
    main(loaded_config, cli_args)
