import unittest

import torch
from torch import nn

import models
from datasets.gir_wrappers import SRImplicitGIRDownsampled
from utils import make_coord


class DummyCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(()))

    def encode_rgb(self, rgb):
        zeros = torch.zeros_like(rgb)
        mu6 = torch.stack((rgb, zeros), dim=2).reshape(
            rgb.shape[0], 6, *rgb.shape[-2:]
        )
        return mu6, {"channel_means": rgb.mean((-2, -1))}


class GIRIntegrationTests(unittest.TestCase):
    def test_wrapper_retains_hr_image_and_matching_sample_indices(self):
        source = torch.rand(3, 20, 24)
        wrapper = SRImplicitGIRDownsampled(
            [source],
            inp_size=(4, 5),
            scale_min=2,
            scale_max=2,
            sample_q=7,
        )
        sample = wrapper[0]
        self.assertEqual(sample["inp"].shape, (3, 4, 5))
        self.assertEqual(sample["gt_img"].shape, (3, 8, 10))
        self.assertEqual(sample["coord"].shape, (7, 2))
        self.assertEqual(sample["sample_idx"].shape, (7,))
        self.assertTrue(torch.all(sample["sample_idx"] < 80))

    def test_six_channel_edsr_liif_forward_backward_freezes_codec(self):
        codec = DummyCodec()
        model = models.make(
            {
                "name": "gir-liif",
                "args": {
                    "codec": codec,
                    "encoder_spec": {
                        "name": "edsr-baseline",
                        "args": {"n_resblocks": 1, "n_feats": 4},
                    },
                    "imnet_spec": {
                        "name": "mlp",
                        "args": {"hidden_list": [8]},
                    },
                },
            }
        )
        image = torch.rand(1, 3, 6, 7)
        coord = make_coord((8, 9)).unsqueeze(0)
        cell = torch.ones_like(coord)
        cell[:, :, 0] *= 2 / 8
        cell[:, :, 1] *= 2 / 9
        prediction = model(image, coord, cell)
        self.assertEqual(prediction.shape, (1, 72, 6))
        prediction.square().mean().backward()
        self.assertIsNone(codec.anchor.grad)
        self.assertTrue(any(
            parameter.grad is not None
            for parameter in model.liif.parameters()
            if parameter.requires_grad
        ))


if __name__ == "__main__":
    unittest.main()
