import copy
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

import models
from models import register
from utils import make_coord


def _supported_kwargs(callable_obj, kwargs):
    """Keep only keyword arguments accepted by a GIR API callable."""
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD
           for p in signature.parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items()
            if key in signature.parameters}


def _construct_codec(checkpoint, codec_args):
    try:
        from gir.codec import GIRCodec
    except ImportError as exc:
        raise ImportError(
            'gir.codec.GIRCodec is required to construct gir-liif. '
            'Install or expose the GIR package before training/inference.'
        ) from exc

    if checkpoint is None:
        raise ValueError(
            'codec_checkpoint is not configured. Point it at a trained GIR/FNO '
            'checkpoint; the repository does not provide one.'
        )

    kwargs = dict(codec_args)
    factories = [
        getattr(GIRCodec, 'from_checkpoint', None),
        getattr(GIRCodec, 'load_from_checkpoint', None),
    ]
    for factory in factories:
        if factory is None:
            continue
        filtered = _supported_kwargs(factory, kwargs)
        try:
            return factory(checkpoint, **filtered)
        except TypeError:
            for key in ('checkpoint', 'checkpoint_path', 'fno_checkpoint'):
                try:
                    return factory(**_supported_kwargs(
                        factory, dict(filtered, **{key: checkpoint})))
                except TypeError:
                    continue

    constructor_kwargs = dict(kwargs)
    try:
        signature = inspect.signature(GIRCodec)
        names = signature.parameters
    except (TypeError, ValueError):
        names = {}
    for key in ('checkpoint', 'checkpoint_path', 'fno_checkpoint'):
        if key in names:
            constructor_kwargs[key] = checkpoint
            return GIRCodec(**_supported_kwargs(GIRCodec, constructor_kwargs))
    return GIRCodec(checkpoint, **_supported_kwargs(GIRCodec, constructor_kwargs))


@register('gir-liif')
class GIRLIIF(nn.Module):
    """Frozen RGB-to-mu codec followed by an independent six-channel LIIF."""

    def __init__(self, encoder_spec, imnet_spec=None, codec_checkpoint=None,
                 codec_args=None, measure_eps=1e-6, grid_range=(-5.0, 5.0),
                 local_ensemble=True, feat_unfold=True, cell_decode=True,
                 codec=None):
        super().__init__()

        encoder_spec = copy.deepcopy(encoder_spec)
        if encoder_spec.get('name') != 'edsr-baseline':
            raise ValueError('gir-liif requires encoder_spec.name=edsr-baseline')
        encoder_args = encoder_spec.setdefault('args', {})
        encoder_args['n_colors'] = 6
        encoder_args['no_upsampling'] = True

        if imnet_spec is None:
            raise ValueError('gir-liif requires a six-channel imnet_spec')
        imnet_spec = copy.deepcopy(imnet_spec)
        imnet_spec.setdefault('args', {})['out_dim'] = 6

        self.liif = models.make({
            'name': 'liif_old',
            'args': {
                'encoder_spec': encoder_spec,
                'imnet_spec': imnet_spec,
                'local_ensemble': local_ensemble,
                'feat_unfold': feat_unfold,
                'cell_decode': cell_decode,
            },
        })

        codec_args = copy.deepcopy(codec_args or {})
        codec_args.setdefault('measure_eps', measure_eps)
        codec_args.setdefault('grid_range', tuple(grid_range))
        self.codec = codec if codec is not None else _construct_codec(
            codec_checkpoint, codec_args)
        if not isinstance(self.codec, nn.Module):
            raise TypeError('GIRCodec must be an nn.Module')
        self._freeze_codec()

        self.measure_eps = measure_eps
        self.grid_range = tuple(grid_range)
        self.codec_checkpoint = codec_checkpoint
        self.encoder_spec = encoder_spec
        self.imnet_spec = imnet_spec
        self._last_encode_metadata = None

    def _freeze_codec(self):
        self.codec.eval()
        for parameter in self.codec.parameters():
            parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.codec.eval()
        return self

    @staticmethod
    def _validate_mu6(mu6, rgb):
        if not torch.is_tensor(mu6) or mu6.ndim != 4 or mu6.shape[1] != 6:
            raise ValueError(
                'GIRCodec.encode_rgb must return mu6 with shape (B,6,H,W)')
        if mu6.shape[0] != rgb.shape[0]:
            raise ValueError('mu6 and RGB batch dimensions do not match')
        if not torch.isfinite(mu6).all():
            raise ValueError('GIRCodec produced non-finite mu values')

    def encode_target_rgb(self, rgb):
        """Encode an RGB target without building a codec autograd graph."""
        with torch.no_grad():
            encoded = self.codec.encode_rgb(rgb)
        if isinstance(encoded, tuple):
            mu6, metadata = encoded
        else:
            mu6, metadata = encoded, None
        self._validate_mu6(mu6, rgb)
        return mu6.detach(), metadata

    def gen_feat(self, inp):
        """Encode LR RGB and cache LIIF features for chunked point queries."""
        mu6, metadata = self.encode_target_rgb(inp)
        self._last_encode_metadata = metadata
        return self.liif.gen_feat(mu6)

    def query_mu(self, coord, cell=None):
        """Device-agnostic equivalent of liif_old.query_rgb for mu samples."""
        feat = self.liif.feat
        if self.liif.imnet is None:
            return F.grid_sample(
                feat, coord.flip(-1).unsqueeze(1),
                mode='nearest', align_corners=False
            )[:, :, 0, :].permute(0, 2, 1)

        if self.liif.feat_unfold:
            feat = F.unfold(feat, 3, padding=1).view(
                feat.shape[0], feat.shape[1] * 9,
                feat.shape[2], feat.shape[3])

        if self.liif.local_ensemble:
            vx_list, vy_list, eps_shift = [-1, 1], [-1, 1], 1e-6
        else:
            vx_list, vy_list, eps_shift = [0], [0], 0

        rx = 1 / feat.shape[-2]
        ry = 1 / feat.shape[-1]
        feat_coord = make_coord(
            feat.shape[-2:], flatten=False
        ).to(device=feat.device, dtype=feat.dtype)
        feat_coord = feat_coord.permute(2, 0, 1).unsqueeze(0).expand(
            feat.shape[0], 2, *feat.shape[-2:])

        predictions = []
        areas = []
        for vx in vx_list:
            for vy in vy_list:
                shifted = coord.clone()
                shifted[:, :, 0] += vx * rx + eps_shift
                shifted[:, :, 1] += vy * ry + eps_shift
                shifted.clamp_(-1 + 1e-6, 1 - 1e-6)

                query_feat = F.grid_sample(
                    feat, shifted.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False
                )[:, :, 0, :].permute(0, 2, 1)
                query_coord = F.grid_sample(
                    feat_coord, shifted.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False
                )[:, :, 0, :].permute(0, 2, 1)
                rel_coord = coord - query_coord
                rel_coord[:, :, 0] *= feat.shape[-2]
                rel_coord[:, :, 1] *= feat.shape[-1]
                imnet_input = torch.cat([query_feat, rel_coord], dim=-1)

                if self.liif.cell_decode:
                    if cell is None:
                        raise ValueError('cell is required when cell_decode=True')
                    rel_cell = cell.clone()
                    rel_cell[:, :, 0] *= feat.shape[-2]
                    rel_cell[:, :, 1] *= feat.shape[-1]
                    imnet_input = torch.cat([imnet_input, rel_cell], dim=-1)

                batch_size, query_count = coord.shape[:2]
                prediction = self.liif.imnet(
                    imnet_input.reshape(batch_size * query_count, -1)
                ).reshape(batch_size, query_count, 6)
                predictions.append(prediction)
                areas.append(
                    torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1]) + 1e-9)

        total_area = torch.stack(areas).sum(dim=0)
        if self.liif.local_ensemble:
            areas[0], areas[3] = areas[3], areas[0]
            areas[1], areas[2] = areas[2], areas[1]
        result = torch.zeros_like(predictions[0])
        for prediction, area in zip(predictions, areas):
            result = result + prediction * (area / total_area).unsqueeze(-1)
        return result

    # Keep the established LIIF chunk-query name used by existing evaluators.
    def query_rgb(self, coord, cell=None):
        return self.query_mu(coord, cell)

    def forward(self, inp, coord, cell):
        self.gen_feat(inp)
        return self.query_mu(coord, cell)

    def decode_full_mu(self, mu6, metadata=None, return_aux=False, **kwargs):
        """Decode a full (B,6,H,W) mu grid with the frozen codec."""
        if mu6.ndim != 4 or mu6.shape[1] != 6:
            raise ValueError('decode_full_mu expects shape (B,6,H,W)')
        if metadata is None:
            metadata = self._last_encode_metadata
        decode_kwargs = dict(kwargs)
        if metadata is not None:
            decode_kwargs['metadata'] = metadata
        decode = self.codec.decode_mu
        with torch.no_grad():
            decoded = decode(mu6, **_supported_kwargs(decode, decode_kwargs))
        if return_aux:
            return decoded
        if isinstance(decoded, (tuple, list)):
            return decoded[0]
        if isinstance(decoded, dict):
            for key in ('rgb', 'image', 'reconstruction'):
                if key in decoded:
                    return decoded[key]
            raise KeyError('decode_mu dict output has no RGB/image entry')
        return decoded
