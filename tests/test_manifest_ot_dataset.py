from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_gir_fno import ManifestOTDataset, canonicalize_manifest_entry


class ManifestAliasTests(unittest.TestCase):
    def test_canonicalize_accepts_prepare_div2k_fields(self) -> None:
        entry = canonicalize_manifest_entry(
            {
                "measure_path": "/tmp/measure.npy",
                "mesh_norm_path": "/tmp/mesh.npy",
                "channel_mean": 0.4,
                "size": 48,
                "split": "valid",
                "status": "complete",
            }
        )
        self.assertEqual(entry["input_path"], "/tmp/measure.npy")
        self.assertEqual(entry["mesh_path"], "/tmp/mesh.npy")
        self.assertEqual(entry["mean"], 0.4)

    def test_dataset_reads_pilot_aliases_and_skips_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            measure = np.ones((1, 4, 4), dtype=np.float32)
            mesh = np.stack(
                np.meshgrid(
                    np.linspace(0.0, 1.0, 4, dtype=np.float32),
                    np.linspace(1.0, 0.0, 4, dtype=np.float32),
                    indexing="xy",
                ),
                axis=0,
            )
            measure_path = root / "measure.npy"
            mesh_path = root / "mesh.npy"
            np.save(measure_path, measure)
            np.save(mesh_path, mesh)
            records = [
                {
                    "sample_id": "valid_good",
                    "split": "valid",
                    "status": "complete",
                    "size": 4,
                    "measure_path": str(measure_path),
                    "mesh_norm_path": str(mesh_path),
                    "channel_mean": 0.5,
                    "measure_eps": 1e-6,
                },
                {
                    "sample_id": "valid_bad",
                    "split": "valid",
                    "status": "quarantine",
                    "size": 4,
                    "measure_path": str(measure_path),
                    "mesh_norm_path": str(mesh_path),
                    "channel_mean": 0.5,
                    "quarantine_reason": "mu_ge_1",
                },
                {
                    "sample_id": "train_holdout",
                    "split": "train",
                    "status": "complete",
                    "size": 80,
                    "measure_path": str(measure_path),
                    "mesh_norm_path": str(mesh_path),
                    "channel_mean": 0.5,
                },
            ]
            manifest = root / "valid.jsonl"
            manifest.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            dataset = ManifestOTDataset(
                manifest_path=root,
                split="val",
                measure_eps=1e-6,
                holdout_sizes=[80],
            )
            self.assertEqual(len(dataset), 1)
            sample = dataset[0]
            self.assertEqual(tuple(sample["density"].shape), (4, 4, 1))
            self.assertEqual(tuple(sample["mesh"].shape), (2, 4, 4))
            self.assertAlmostEqual(float(sample["mean"]), 0.5)

    def test_holdout_can_be_included_for_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            measure = np.ones((1, 4, 4), dtype=np.float32)
            mesh = np.zeros((2, 4, 4), dtype=np.float32)
            np.save(root / "measure.npy", measure)
            np.save(root / "mesh.npy", mesh)
            (root / "train.jsonl").write_text(
                json.dumps(
                    {
                        "sample_id": "train_80",
                        "split": "train",
                        "status": "complete",
                        "size": 80,
                        "measure_path": str(root / "measure.npy"),
                        "mesh_norm_path": str(root / "mesh.npy"),
                        "channel_mean": 0.25,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ManifestOTDataset(
                    manifest_path=root,
                    split="train",
                    measure_eps=1e-6,
                    holdout_sizes=[80],
                )
            dataset = ManifestOTDataset(
                manifest_path=root,
                split="train",
                measure_eps=1e-6,
                holdout_sizes=[80],
                include_holdout=True,
            )
            self.assertEqual(len(dataset), 1)


if __name__ == "__main__":
    unittest.main()
