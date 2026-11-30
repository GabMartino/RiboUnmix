from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Dataloaders.RiboUnmixMultiDataset.RiboUnmixMultiDataset import (
    RiboUnmixMultiDataset,
)
from Models.RiboUnmixLightningModule import (
    profile_pcc,
    reduce_per_sample_quantity,
    replica_nb_scores,
)
from main_ribounmix_multidataset import load_weights_only


def _load_weighting_module():
    path = ROOT / "Datasets" / "data" / "weight_hek_riboseq_codon_replicas.py"
    spec = importlib.util.spec_from_file_location("weight_hek_test_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import weighting script from {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class WeightAndLossContractTests(unittest.TestCase):
    def test_checkpoint_loading_rejects_partial_state(self) -> None:
        model = nn.Linear(2, 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.ckpt"
            torch.save({"state_dict": {"weight": model.weight.detach().clone()}}, path)
            with self.assertRaisesRegex(RuntimeError, "Partial or legacy"):
                load_weights_only(model, path)

    def test_zero_coverage_row_is_absent_and_weights_above_one_survive(self) -> None:
        weighting = _load_weighting_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "synthetic.parquet"
            output_path = root / "weighted.parquet"
            pd.DataFrame(
                {
                    "id": ["t1", "t2", "t3"],
                    "ribo": [
                        np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
                        np.asarray([0.0, 2.0, 0.0], dtype=np.float32),
                        np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
                    ],
                    "ribo_cds_replicas": [
                        [np.asarray([0.0, 0.0, 0.0], dtype=np.float32)],
                        [np.asarray([0.0, 2.0, 0.0], dtype=np.float32)],
                        [np.asarray([1.0, 1.0, 1.0], dtype=np.float32)],
                    ],
                    "replica_ids": [["r1"], ["r1"], ["r1"]],
                }
            ).to_parquet(input_path, index=False)

            summary = weighting.add_weights(input_path, output_path)
            output = pd.read_parquet(output_path)

            self.assertEqual(output["id"].tolist(), ["t2", "t3"])
            self.assertEqual(summary["removed_transcripts"], 1)
            self.assertTrue(bool((output["weight"] > 0.0).all()))
            self.assertGreater(float(output["weight"].max()), 1.0)
            self.assertAlmostEqual(float(output["weight"].median()), 1.0, places=6)
            for column in ("weight", "weight_raw", "coverage", "read_density"):
                self.assertEqual(output[column].dtype, np.dtype("float32"))

    def test_runtime_rejects_a_zero_transcript_weight(self) -> None:
        dataset = RiboUnmixMultiDataset.__new__(RiboUnmixMultiDataset)
        dataset._sample_weight_cache = {}
        dataset.data_records = {"sample_weights": {"t": {"d": 0.0}}}
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            dataset._get_sample_weight("t", "d")

    def test_dataset_balanced_reducer_preserves_weights_and_gradients(self) -> None:
        values = torch.tensor([1.0, 3.0, 10.0], requires_grad=True)
        dataset_ids = torch.tensor([0, 0, 1])
        weights = torch.tensor([3.0, 1.0, 2.0])

        result = reduce_per_sample_quantity(
            values,
            weights,
            dataset_ids,
            mode="dataset_balanced",
        )
        self.assertAlmostEqual(float(result.detach()), 5.75)
        result.backward()
        torch.testing.assert_close(
            values.grad,
            torch.tensor([0.375, 0.125, 0.5]),
        )

    def test_dataset_balanced_reducer_rejects_zero_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            reduce_per_sample_quantity(
                torch.tensor([1.0, 2.0]),
                torch.tensor([1.0, 0.0]),
                torch.tensor([0, 1]),
                mode="dataset_balanced",
            )

    def test_reducer_accumulates_mixed_precision_values_in_float32(self) -> None:
        values = torch.tensor([1.0, 3.0], dtype=torch.float16, requires_grad=True)
        result = reduce_per_sample_quantity(
            values,
            torch.tensor([1.25, 0.75]),
            torch.tensor([0, 0]),
            mode="dataset_balanced",
        )
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(result)))
        result.backward()
        self.assertTrue(bool(torch.isfinite(values.grad).all()))

    def test_pcc_matches_ordinary_pearson_when_well_conditioned(self) -> None:
        prediction = torch.linspace(0.5, 1.5, 1_000, dtype=torch.float32).reshape(1, -1)
        target = torch.linspace(0.2, 1.3, 1_000, dtype=torch.float32).reshape(1, -1)
        corr, valid = profile_pcc(
            prediction,
            target,
            torch.ones_like(prediction, dtype=torch.bool),
        )
        self.assertTrue(bool(valid.all()))
        expected = torch.corrcoef(torch.cat((prediction, target), dim=0))[0, 1]
        torch.testing.assert_close(
            corr,
            expected.reshape(1),
            rtol=1.0e-5,
            atol=1.0e-6,
        )

    def test_replica_nb_scores_excludes_masked_replicas(self) -> None:
        counts = torch.tensor([[[1.0, 2.0], [999.0, 999.0]], [[999.0, 999.0], [3.0, 4.0]]])
        log_mu = torch.zeros(2, 2)
        log_alpha = torch.zeros(2, 2)
        domain = torch.ones(2, 2, dtype=torch.bool)
        rm = torch.tensor([[True, False], [False, True]])
        actual = replica_nb_scores(counts, log_mu, log_alpha, domain, rm)
        expected_0 = replica_nb_scores(counts[:1, :1], log_mu[:1], log_alpha[:1], domain[:1], torch.ones(1, 1, dtype=torch.bool))
        expected_1 = replica_nb_scores(counts[1:, 1:], log_mu[1:], log_alpha[1:], domain[1:], torch.ones(1, 1, dtype=torch.bool))
        torch.testing.assert_close(actual, torch.cat([expected_0, expected_1]))


if __name__ == "__main__":
    unittest.main()
