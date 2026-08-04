import math
import random

import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

from datasets import register
from datasets.wrappers import resize_fn
from utils import make_coord


@register('sr-implicit-gir-downsampled')
class SRImplicitGIRDownsampled(Dataset):
    """Continuous-scale RGB pairs retaining the complete HR target image."""

    def __init__(self, dataset, inp_size=None, scale_min=1, scale_max=None,
                 augment=False, sample_q=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.scale_min = float(scale_min)
        self.scale_max = float(
            self.scale_min if scale_max is None else scale_max)
        if self.scale_min <= 0 or self.scale_max < self.scale_min:
            raise ValueError('scale range must satisfy 0 < scale_min <= scale_max')
        self.augment = augment
        self.sample_q = sample_q

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def _input_shape(inp_size):
        if isinstance(inp_size, (tuple, list)):
            if len(inp_size) != 2:
                raise ValueError('inp_size sequence must contain (height, width)')
            return int(inp_size[0]), int(inp_size[1])
        size = int(inp_size)
        return size, size

    def __getitem__(self, idx):
        img = self.dataset[idx]
        if img.ndim != 3 or img.shape[0] != 3:
            raise ValueError('GIR wrapper expects an RGB tensor with shape (3,H,W)')
        scale = random.uniform(self.scale_min, self.scale_max)

        if self.inp_size is None:
            h_lr = math.floor(img.shape[-2] / scale + 1e-9)
            w_lr = math.floor(img.shape[-1] / scale + 1e-9)
            if h_lr < 1 or w_lr < 1:
                raise ValueError('scale is too large for this source image')
            h_hr = round(h_lr * scale)
            w_hr = round(w_lr * scale)
            crop_hr = img[:, :h_hr, :w_hr]
            crop_lr = resize_fn(crop_hr, (h_lr, w_lr))
        else:
            h_lr, w_lr = self._input_shape(self.inp_size)
            h_hr = round(h_lr * scale)
            w_hr = round(w_lr * scale)
            if h_hr > img.shape[-2] or w_hr > img.shape[-1]:
                raise ValueError(
                    'requested HR crop ({},{}) exceeds image shape ({},{})'.format(
                        h_hr, w_hr, img.shape[-2], img.shape[-1]))
            top = random.randint(0, img.shape[-2] - h_hr)
            left = random.randint(0, img.shape[-1] - w_hr)
            crop_hr = img[:, top:top + h_hr, left:left + w_hr]
            crop_lr = resize_fn(crop_hr, (h_lr, w_lr))

        if self.augment:
            flip_h = random.random() < 0.5
            flip_w = random.random() < 0.5
            transpose = random.random() < 0.5

            def apply_augment(tensor):
                if flip_h:
                    tensor = tensor.flip(-2)
                if flip_w:
                    tensor = tensor.flip(-1)
                if transpose:
                    tensor = tensor.transpose(-2, -1)
                return tensor

            crop_lr = apply_augment(crop_lr)
            crop_hr = apply_augment(crop_hr)

        crop_lr = crop_lr.contiguous()
        crop_hr = crop_hr.contiguous()
        h_hr, w_hr = crop_hr.shape[-2:]
        coord = make_coord((h_hr, w_hr))
        pixel_count = coord.shape[0]

        if self.sample_q is None:
            sample_idx = torch.arange(pixel_count, dtype=torch.long)
        else:
            if self.sample_q > pixel_count:
                raise ValueError(
                    'sample_q={} exceeds HR pixel count={}'.format(
                        self.sample_q, pixel_count))
            sample_idx = torch.randperm(pixel_count)[:self.sample_q]
            coord = coord[sample_idx]

        cell = torch.ones_like(coord)
        cell[:, 0] *= 2 / h_hr
        cell[:, 1] *= 2 / w_hr
        actual_scale = torch.tensor([
            h_hr / crop_lr.shape[-2],
            w_hr / crop_lr.shape[-1],
        ], dtype=torch.float32)

        return {
            'inp': crop_lr,
            'gt_img': crop_hr,
            'coord': coord,
            'cell': cell,
            'sample_idx': sample_idx,
            'scale': actual_scale,
        }


def gir_collate_fn(samples):
    """Safely collate fixed-size fields while retaining variable images."""
    if not samples:
        return {}
    keys = samples[0].keys()
    if any(sample.keys() != keys for sample in samples):
        raise ValueError('all samples in a GIR batch must have identical keys')

    batch = {}
    for key in keys:
        values = [sample[key] for sample in samples]
        if key == 'gt_img':
            batch[key] = values
            continue
        try:
            batch[key] = default_collate(values)
        except (RuntimeError, TypeError):
            batch[key] = values
    return batch
