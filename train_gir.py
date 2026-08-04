"""Train the GIR mu-domain LIIF without changing the RGB baseline entrypoint."""

import argparse
import copy
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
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


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_data_loader(spec, training, device):
    if spec is None:
        return None
    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
    return DataLoader(
        dataset,
        batch_size=spec.get('batch_size', 1),
        shuffle=training,
        num_workers=spec.get('num_workers', 4),
        pin_memory=(device.type == 'cuda'),
        collate_fn=gir_collate_fn,
    )


def _batch_size(batch):
    gt_images = batch['gt_img']
    return len(gt_images) if isinstance(gt_images, list) else gt_images.shape[0]


def iter_batch_samples(batch):
    """Yield individual samples whether each collated field stacked or not."""
    count = _batch_size(batch)
    for index in range(count):
        sample = {}
        for key, value in batch.items():
            sample[key] = value[index]
        yield sample


def _with_batch_dim(tensor, expected_dims):
    if tensor.ndim == expected_dims - 1:
        return tensor.unsqueeze(0)
    return tensor


def _full_prediction_grid(prediction, sample_idx, height, width):
    pixel_count = height * width
    if sample_idx.numel() != pixel_count:
        return None
    if torch.unique(sample_idx).numel() != pixel_count:
        return None
    grid_flat = prediction.new_empty(prediction.shape[0], pixel_count, 6)
    scatter_idx = sample_idx.view(1, -1, 1).expand(
        prediction.shape[0], -1, 6)
    grid_flat.scatter_(1, scatter_idx, prediction)
    return grid_flat.transpose(1, 2).reshape(
        prediction.shape[0], 6, height, width)


def compute_gir_loss(model, sample, device, loss_config):
    inp = _with_batch_dim(sample['inp'].to(device), 4)
    gt_img = _with_batch_dim(sample['gt_img'].to(device), 4)
    coord = _with_batch_dim(sample['coord'].to(device), 3)
    cell = _with_batch_dim(sample['cell'].to(device), 3)
    sample_idx = sample['sample_idx'].to(
        device=device, dtype=torch.long).reshape(-1)

    target_mu, _ = model.encode_target_rgb(gt_img)
    target_points = target_mu.flatten(2).transpose(1, 2).index_select(
        1, sample_idx)
    prediction = model(inp, coord, cell)

    l1 = F.l1_loss(prediction, target_points)
    max_magnitude = float(loss_config.get('max_mu_magnitude', 0.99))
    mu_pairs = prediction.reshape(*prediction.shape[:-1], 3, 2)
    magnitude = torch.linalg.vector_norm(mu_pairs, dim=-1)
    magnitude_loss = F.relu(magnitude - max_magnitude).mean()

    smoothness_loss = prediction.new_zeros(())
    if float(loss_config.get('smoothness_weight', 0.0)) != 0:
        full_grid = _full_prediction_grid(
            prediction, sample_idx, gt_img.shape[-2], gt_img.shape[-1])
        if full_grid is not None:
            smooth_h = torch.abs(
                full_grid[:, :, 1:, :] - full_grid[:, :, :-1, :]).mean()
            smooth_w = torch.abs(
                full_grid[:, :, :, 1:] - full_grid[:, :, :, :-1]).mean()
            smoothness_loss = smooth_h + smooth_w

    total = (
        float(loss_config.get('l1_weight', 1.0)) * l1
        + float(loss_config.get('magnitude_weight', 0.0)) * magnitude_loss
        + float(loss_config.get('smoothness_weight', 0.0)) * smoothness_loss
    )
    return total, {
        'l1': l1,
        'magnitude': magnitude_loss,
        'smoothness': smoothness_loss,
    }


def run_epoch(loader, model, device, loss_config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    sums = {'total': 0.0, 'l1': 0.0, 'magnitude': 0.0, 'smoothness': 0.0}
    sample_count = 0
    progress = tqdm(loader, leave=False, desc='train' if training else 'val')

    for batch in progress:
        if training:
            optimizer.zero_grad(set_to_none=True)
        sample_losses = []
        sample_terms = []
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for sample in iter_batch_samples(batch):
                total, terms = compute_gir_loss(
                    model, sample, device, loss_config)
                sample_losses.append(total)
                sample_terms.append(terms)
            batch_loss = torch.stack(sample_losses).mean()
        if training:
            batch_loss.backward()
            optimizer.step()

        for total, terms in zip(sample_losses, sample_terms):
            sums['total'] += total.detach().item()
            for key in terms:
                sums[key] += terms[key].detach().item()
            sample_count += 1
        progress.set_postfix(l1=sums['l1'] / max(sample_count, 1))

    if sample_count == 0:
        raise RuntimeError('empty data loader')
    return {key: value / sample_count for key, value in sums.items()}


def make_model_spec(config, fno_checkpoint=None):
    spec = copy.deepcopy(config['model'])
    args = spec.setdefault('args', {})
    checkpoint = fno_checkpoint
    if checkpoint is None:
        checkpoint = config.get('fno_checkpoint')
    if checkpoint is not None:
        args['codec_checkpoint'] = checkpoint
    args.setdefault('measure_eps', config.get('measure_eps', 1e-6))
    args.setdefault('grid_range', config.get('grid_range', [-5.0, 5.0]))
    return spec


def make_optimizer(model, spec):
    trainable = [parameter for parameter in model.parameters()
                 if parameter.requires_grad]
    if not trainable:
        raise RuntimeError('gir-liif has no trainable parameters')
    codec_ids = {id(parameter) for parameter in model.codec.parameters()}
    if any(id(parameter) in codec_ids for parameter in trainable):
        raise RuntimeError('frozen GIR/FNO parameters leaked into the optimizer')
    name = spec['name'].lower()
    optimizer_cls = {'adam': torch.optim.Adam, 'sgd': torch.optim.SGD}[name]
    return optimizer_cls(trainable, **spec.get('args', {}))


def checkpoint_payload(model, model_spec, optimizer, optimizer_spec,
                       scheduler, epoch, best_val):
    saved_model_spec = copy.deepcopy(model_spec)
    saved_model_spec['sd'] = model.state_dict()
    saved_optimizer_spec = copy.deepcopy(optimizer_spec)
    saved_optimizer_spec['sd'] = optimizer.state_dict()
    return {
        'model': saved_model_spec,
        'optimizer': saved_optimizer_spec,
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'epoch': epoch,
        'best_val_l1': best_val,
    }


def main(config, args):
    device = resolve_device(args.device)
    seed_everything(config.get('seed', 42))

    save_dir = args.save_dir or config.get(
        'output_dir', './save/_train-edsr-baseline-liif-gir')
    if args.name:
        save_dir = os.path.join(save_dir, args.name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'config.yaml'), 'w') as file:
        yaml.safe_dump(config, file, sort_keys=False)

    train_loader = make_data_loader(config['train_dataset'], True, device)
    val_loader = make_data_loader(config.get('val_dataset'), False, device)
    model_spec = make_model_spec(config, args.fno_checkpoint)
    optimizer_spec = copy.deepcopy(config['optimizer'])
    resume_path = args.resume or config.get('resume')
    start_epoch = 1
    best_val = float('inf')

    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device)
        model_spec = copy.deepcopy(checkpoint['model'])
        if args.fno_checkpoint:
            model_spec['args']['codec_checkpoint'] = args.fno_checkpoint
        model = models.make(model_spec, load_sd=True).to(device)
        optimizer = make_optimizer(model, optimizer_spec)
        optimizer.load_state_dict(checkpoint['optimizer']['sd'])
        start_epoch = checkpoint['epoch'] + 1
        best_val = checkpoint.get('best_val_l1', best_val)
    else:
        model = models.make(model_spec).to(device)
        optimizer = make_optimizer(model, optimizer_spec)

    scheduler_config = config.get('multi_step_lr')
    scheduler = (
        MultiStepLR(optimizer, **scheduler_config)
        if scheduler_config is not None else None
    )
    if resume_path and scheduler is not None and checkpoint.get('scheduler'):
        scheduler.load_state_dict(checkpoint['scheduler'])

    trainable_count = sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad)
    print('device={}, trainable_parameters={:,}'.format(
        device, trainable_count))
    loss_config = config.get('loss', {})
    epoch_max = int(config['epoch_max'])
    epoch_val = int(config.get('epoch_val', 1))
    epoch_save = config.get('epoch_save')

    for epoch in range(start_epoch, epoch_max + 1):
        train_metrics = run_epoch(
            train_loader, model, device, loss_config, optimizer)
        if scheduler is not None:
            scheduler.step()

        val_metrics = None
        if val_loader is not None and epoch % epoch_val == 0:
            val_metrics = run_epoch(
                val_loader, model, device, loss_config, optimizer=None)
        monitored_l1 = (
            val_metrics['l1'] if val_metrics is not None
            else train_metrics['l1'] if val_loader is None else None
        )
        is_best = monitored_l1 is not None and monitored_l1 < best_val
        if is_best:
            best_val = monitored_l1

        payload = checkpoint_payload(
            model, model_spec, optimizer, optimizer_spec,
            scheduler, epoch, best_val)
        torch.save(payload, os.path.join(save_dir, 'epoch-last.pth'))
        if is_best:
            torch.save(payload, os.path.join(save_dir, 'epoch-best.pth'))
        if epoch_save and epoch % int(epoch_save) == 0:
            torch.save(
                payload, os.path.join(save_dir, 'epoch-{}.pth'.format(epoch)))

        message = 'epoch {}/{} train_mu_l1={:.6f}'.format(
            epoch, epoch_max, train_metrics['l1'])
        if val_metrics is not None:
            message += ' val_mu_l1={:.6f}'.format(val_metrics['l1'])
        print(message)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        default='configs/train-div2k/train-edsr-baseline-liif-gir.yaml')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--fno-checkpoint')
    parser.add_argument('--resume')
    parser.add_argument('--save-dir')
    parser.add_argument('--name')
    cli_args = parser.parse_args()
    with open(cli_args.config, 'r') as config_file:
        loaded_config = yaml.safe_load(config_file)
    main(loaded_config, cli_args)
