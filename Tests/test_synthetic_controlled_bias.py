"""Small scientific-contract tests for the controlled synthetic generator."""
from __future__ import annotations

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from Models.RiboUnmix import RiboUnmix
from Models.RiboUnmixLightningModule import RiboUnmixLightningModule

from run_synthetic_controlled_bias import (
    _features,
    _fixed_gene_split,
    _log_biases,
    _mean_one,
    _oracle,
    _sample_nb2,
    _seed_for,
    _export_L_from_multidataset_prediction,
    _resolved_config,
    _preflight_training_configs,
)


class SyntheticControlledBiasTests(unittest.TestCase):
    def setUp(self) -> None:
        self.q = _mean_one(np.array([0.5, 1.0, 2.0, 1.0, 0.75, 1.5]))
        self.f1 = np.array([-1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
        self.f2 = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0])

    def test_complementary_bias_has_exact_q_reference(self) -> None:
        logs = _log_biases(self.f1, self.f2, {"kind": "complementary"}, 0.5)
        H, h, g, error = _oracle(self.q, logs)
        np.testing.assert_allclose(H, self.q, atol=1e-12)
        np.testing.assert_allclose(0.5 * (g[0] + g[1]), 0.0, atol=1e-12)
        self.assertLess(error, 1e-12)
        for expected, correction in zip(h, g, strict=True):
            np.testing.assert_allclose(_mean_one(H * np.exp(correction)), expected)

    def test_unbalanced_reference_is_analytically_distorted(self) -> None:
        kappa = 0.5
        logs = _log_biases(self.f1, self.f2, {"kind": "unbalanced", "kappa": kappa}, 0.5)
        H, _, _, _ = _oracle(self.q, logs)
        np.testing.assert_allclose(H, _mean_one(self.q * np.exp(0.125 * self.f1)))
        self.assertGreater(float(np.max(np.abs(H - self.q))), 0.01)

    def test_shared_artifact_survives_complementary_biases(self) -> None:
        logs = _log_biases(
            self.f1, self.f2, {"kind": "shared_artifact", "lambda": 0.5}, 0.5
        )
        H, _, _, _ = _oracle(self.q, logs)
        np.testing.assert_allclose(H, _mean_one(self.q * np.exp(0.25 * self.f2)))

    def test_no_bias_reference_and_fixed_mean(self) -> None:
        zeros = _log_biases(self.f1, self.f2, {"kind": "no_bias"}, 0.5)
        H, h, g, _ = _oracle(self.q, zeros)
        np.testing.assert_allclose(H, self.q)
        for shape, correction in zip(h, g, strict=True):
            np.testing.assert_allclose(shape, self.q)
            np.testing.assert_allclose(correction, 0.0, atol=1e-12)

    def test_resolved_arms_initialize_with_fixed_dispersion(self) -> None:
        project = Path(__file__).resolve().parents[1]
        base = yaml.safe_load((project / "config/config_ribounmix_synthetic.yaml").read_text())
        design = {
            "training_seed": 42,
            "max_cds_codons": 4000,
            "nb2_alpha": 0.1,
        }
        inputs = {"sequences": project / "Datasets/data/sequence/unused_for_this_test.parquet"}
        tasks = []
        configs = {}
        for arm in ("full_original", "full_normalized", "gamma_unity"):
            with self.subTest(arm=arm):
                cfg = _resolved_config(
                    base, design, inputs, project / "results/unused_for_this_test",
                    f"test_{arm}", "no_bias", arm,
                )
                tasks.append({"arm": arm, "task_id": f"test_{arm}"})
                configs[f"test_{arm}"] = cfg
                model = torch.nn.Identity()
                model.FORMULATION = RiboUnmix.FORMULATION
                model.alpha_mode = "fixed"
                model.fixed_alpha = 0.1
                module = RiboUnmixLightningModule(
                    model,
                    OmegaConf.create(cfg),
                    dataset_encoding={"controlled_A": 0, "controlled_B": 1},
                )
                self.assertEqual(module.experiment_mode, "fixed_alpha")
                self.assertEqual(module.alpha_mode, "fixed")
                self.assertEqual(module.nb_mean_gradient_beta, 0.0)
        _preflight_training_configs(tasks, configs)

    def test_sequence_features_use_sense_codons_only(self) -> None:
        f1, f2 = _features(b"ATG" + b"GCC" + b"TAA", {"gc_third": 0.5, "a_first": 0.5})
        np.testing.assert_array_equal(f1, [1.0, 1.0])
        np.testing.assert_array_equal(f2, [1.0, -1.0])

    def test_count_substreams_are_deterministic_and_distinct(self) -> None:
        mean = np.full(2000, 2.0)
        a = _sample_nb2(mean, 0.1, _seed_for(42, "regime", "tid", "A", 0))
        same = _sample_nb2(mean, 0.1, _seed_for(42, "regime", "tid", "A", 0))
        b = _sample_nb2(mean, 0.1, _seed_for(42, "regime", "tid", "B", 0))
        np.testing.assert_array_equal(a, same)
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(np.issubdtype(a.dtype, np.integer))
        self.assertTrue(bool(np.all(a >= 0)))

    def test_gene_disjoint_split_is_exact_and_deterministic(self) -> None:
        eligible = {
            f"tx{i:03d}": {
                "gene_id": "shared_gene" if i < 3 else f"gene{i:03d}",
                "sense_length": 200 + i,
                "stratum": "length_0_css_0",
            }
            for i in range(100)
        }
        design = {"test_fraction": 0.1, "validation_fraction": 0.1, "split_seed": 42}
        folds = _fixed_gene_split(eligible, design)
        self.assertEqual(folds, _fixed_gene_split(eligible, design))
        self.assertEqual({name: len(ids) for name, ids in folds.items()},
                         {"train": 80, "validation": 10, "test": 10})
        shared_assignment = [name for name, ids in folds.items() if "tx000" in ids][0]
        self.assertTrue({"tx000", "tx001", "tx002"}.issubset(folds[shared_assignment]))
        self.assertEqual(len(set().union(*(set(ids) for ids in folds.values()))), 100)

    def test_multidataset_test_prediction_exports_one_aligned_L(self) -> None:
        rows = [
            {
                "transcript_id": "tx1", "dataset_id": dataset_id, "length": 3,
                "mask": [True, True, True], "codon_ids": [1, 2, 3],
                "L_bio": [0.5, 1.0, 1.5],
            }
            for dataset_id in (0, 1)
        ]
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "prediction.parquet"
            output = Path(temporary) / "L.parquet"
            pq.write_table(pa.Table.from_pylist(rows), source)
            count = _export_L_from_multidataset_prediction(source, output, ["tx1"], "test")
            self.assertEqual(count, 1)
            exported = pq.read_table(output).to_pylist()
            self.assertEqual(exported[0]["transcript_id"], "tx1")
            self.assertEqual(exported[0]["codon_ids"], [1, 2, 3])
            rows[1]["codon_ids"] = [1, 9, 3]
            pq.write_table(pa.Table.from_pylist(rows), source)
            with self.assertRaisesRegex(ValueError, "coordinates or masks"):
                _export_L_from_multidataset_prediction(source, output, ["tx1"], "test")


if __name__ == "__main__":
    unittest.main()
