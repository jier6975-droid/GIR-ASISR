import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from gir import (
    FNO2d,
    GIRCodec,
    channels_to_complex,
    complex_to_channels,
    compute_vertex_beltrami,
    create_reference_grid,
    load_fno_checkpoint,
    project_mu,
    recover_rgb_from_mesh_batch,
    solve_mesh_from_mu,
    to_target_measure,
)


class IdentityFNO(nn.Module):
    def forward(self, density):
        batch, height, width, channels = density.shape
        if channels != 1:
            raise ValueError("expected scalar density")
        return create_reference_grid(
            batch,
            height,
            width,
            grid_range=(0.0, 1.0),
            device=density.device,
            dtype=density.dtype,
        )


class GIRCoreTests(unittest.TestCase):
    def test_measure_normalization_is_per_sample_and_channel(self):
        image = torch.rand(2, 3, 5, 7)
        measure, means = to_target_measure(image, eps=1e-6)
        expected = torch.full((2, 3), 35.0)
        self.assertTrue(torch.allclose(measure.sum((-2, -1)), expected))
        self.assertTrue(torch.allclose(means, image.mean((-2, -1))))

    def test_complex_channel_round_trip_and_projection(self):
        mu = torch.complex(torch.randn(2, 3, 4, 5), torch.randn(2, 3, 4, 5))
        channels = complex_to_channels(mu)
        self.assertEqual(channels.shape, (2, 6, 4, 5))
        self.assertTrue(torch.equal(channels_to_complex(channels), mu))
        projected = project_mu(channels, eps=0.01)
        self.assertLessEqual(
            float(channels_to_complex(projected).abs().max()),
            0.990001,
        )

    def test_identity_grid_has_zero_mu_and_exact_inverse(self):
        reference = create_reference_grid(
            1, 6, 8, grid_range=(0.0, 1.0), dtype=torch.float64
        )
        mu = compute_vertex_beltrami(reference, reference)
        self.assertLess(float(mu.abs().max()), 1e-12)
        solved = solve_mesh_from_mu(mu, grid_range=(0.0, 1.0))
        self.assertTrue(torch.allclose(solved, reference, atol=1e-8, rtol=0))

    def test_nontrivial_mu_inverse_reproduces_mu(self):
        reference = create_reference_grid(
            1, 7, 9, grid_range=(0.0, 1.0), dtype=torch.float64
        )
        x, y = reference[:, 0], reference[:, 1]
        envelope = torch.sin(torch.pi * x) * torch.sin(torch.pi * y)
        target = reference.clone()
        target[:, 0] += 0.03 * envelope
        target[:, 1] -= 0.02 * envelope
        mu = compute_vertex_beltrami(reference, target)
        solved = solve_mesh_from_mu(mu, grid_range=(0.0, 1.0))
        reproduced = compute_vertex_beltrami(reference, solved)
        self.assertLess(float((reproduced - mu).abs().mean()), 0.05)

    def test_rectangular_rgb_recovery(self):
        reference = create_reference_grid(2, 5, 7)
        means = torch.tensor([[0.2, 0.4, 0.6], [0.1, 0.3, 0.8]])
        recovered = recover_rgb_from_mesh_batch(
            reference, reference, means, offset=1e-6
        )
        expected = means[:, :, None, None].expand(2, 3, 5, 7)
        self.assertTrue(torch.allclose(recovered, expected, atol=1e-6, rtol=0))

    def test_codec_and_solver_default_to_unit_interval(self):
        codec = GIRCodec(fno=IdentityFNO(), measure_eps=1e-6)
        self.assertEqual(codec.grid_range, (0.0, 1.0))
        reference = create_reference_grid(1, 6, 8)
        self.assertAlmostEqual(float(reference[0, 0].min()), 0.0)
        self.assertAlmostEqual(float(reference[0, 0].max()), 1.0)
        self.assertAlmostEqual(float(reference[0, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(float(reference[0, 1, -1, 0]), 0.0)

    def test_rgb_codec_batch_shape_and_constant_round_trip(self):
        codec = GIRCodec(fno=IdentityFNO(), measure_eps=1e-6)
        values = torch.tensor([[0.2, 0.4, 0.6], [0.1, 0.3, 0.8]])
        rgb = values[:, :, None, None].expand(2, 3, 5, 7).clone()
        mu6, metadata = codec.encode_rgb(rgb)
        self.assertEqual(mu6.shape, (2, 6, 5, 7))
        self.assertLess(float(mu6.abs().max()), 1e-6)
        decoded = codec.decode_mu(mu6, metadata)
        self.assertTrue(torch.allclose(decoded, rgb, atol=1e-5, rtol=0))

    def test_fno_checkpoint_loading(self):
        model = FNO2d(modes1=2, modes2=3, width=4)
        payload = {
            "config": {"model_params": {"modes1": 2, "modes2": 3, "width": 4}},
            "model_state_dict": model.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "fno.pt"
            torch.save(payload, checkpoint)
            loaded = load_fno_checkpoint(checkpoint)
        for expected, actual in zip(model.parameters(), loaded.parameters()):
            self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()
