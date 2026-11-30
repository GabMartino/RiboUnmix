"""Small algebraic and export-contract tests for post-hoc gamma interventions."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import nbinom
import yaml

from analyses.analyze_synthetic_correction_interventions import (
    analyze, intervention_shape, nb2_nll,
)


class SyntheticCorrectionInterventionTests(unittest.TestCase):
    def test_decoder_interventions_keep_L_and_reapply_normalization(self) -> None:
        L = np.asarray([0.6, 1.0, 1.4])
        g_a = np.exp(np.asarray([0.2, -0.2, 0.0]))
        g_b = 1.0 / g_a
        np.testing.assert_allclose(
            intervention_shape(L, g_a, g_b, "gamma_one", normalized_decoder=False), L
        )
        np.testing.assert_allclose(
            intervention_shape(L, g_a, g_b, "swapped", normalized_decoder=False), L * g_b
        )
        for intervention in ("correct", "gamma_one", "swapped"):
            self.assertAlmostEqual(float(intervention_shape(
                L, g_a, g_b, intervention, normalized_decoder=True
            ).mean()), 1.0)

    def test_nb2_matches_scipy_for_raw_integer_replica(self) -> None:
        y = np.asarray([0.0, 1.0, 4.0, 8.0])
        mu = np.asarray([0.2, 1.2, 2.5, 10.0])
        alpha = 0.1
        expected = -nbinom.logpmf(y, 1.0 / alpha, 1.0 / (1.0 + alpha * mu)).mean()
        self.assertAlmostEqual(nb2_nll(y, mu, alpha), float(expected), places=12)

    def test_tiny_campaign_uses_both_raw_replicas_and_writes_matched_rows(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            task_id = "synthetic_controlled_complementary_full_original_seed42"
            task_root = root / "runs" / task_id
            task_root.mkdir(parents=True)
            ids = ["ENST_A", "ENST_B", "ENST_C"]
            (root / "experiment_manifest.json").write_text(json.dumps({
                "study_id": "synthetic_controlled_bias_v1", "smoke_only": False,
                "nb2_alpha": 0.1,
                "tasks": [{"task_id": task_id, "regime": "complementary",
                           "arm": "full_original", "root": str(task_root),
                           "config": str(task_root / "config.yaml")}],
            }), encoding="utf-8")
            (root / "transcript_split_manifest.json").write_text(json.dumps({
                "study_id": "synthetic_controlled_bias_v1", "common_test_ids": ids,
            }), encoding="utf-8")
            (task_root / "config.yaml").write_text(yaml.safe_dump({
                "experiment": {"dataset": ["controlled_A", "controlled_B"]},
                "model": {"mean_correction": "learned", "alpha_mode": "fixed",
                          "fixed_alpha": 0.1, "mass_conservation": False,
                          "gamma_centering": {"mode": "fixed_reference",
                                              "reference": {"weighting": "equal"}}},
            }), encoding="utf-8")
            L = np.asarray([0.6, 1.0, 1.4, 1.0])
            g = np.asarray([0.2, -0.2, 0.0, 0.0])
            raw = (
                np.asarray([[2, 1, 3, 0], [1, 2, 2, 0]], dtype=np.int32),
                np.asarray([[1, 2, 3, 0], [2, 1, 3, 0]], dtype=np.int32),
            )
            predictions = []
            for dataset_id, dataset in enumerate(("controlled_A", "controlled_B")):
                data_rows = []
                for tid in ids:
                    consensus = raw[dataset_id].mean(axis=0)
                    data_rows.append({"id": tid, "ribo": consensus.tolist(),
                                      "ribo_cds_replicas": raw[dataset_id].tolist(),
                                      "replica_ids": ["rep1", "rep2"]})
                    gamma = np.exp(g if dataset_id == 0 else -g)
                    shape = L * gamma
                    scale = float(consensus.mean())
                    predictions.append({
                        "transcript_id": tid, "dataset_id": dataset_id, "length": 4,
                        "mask": [True] * 4, "codon_ids": [1, 2, 3, 44],
                        "L_bio": L.tolist(), "gamma": gamma.tolist(),
                        "normalized_shape": shape.tolist(), "scale_dt": scale,
                        "target": consensus.tolist(), "mu": (scale * shape).tolist(),
                        "log_sigma": [float(np.log(0.1))] * 4,
                    })
                path = root / "data" / "complementary" / f"{dataset}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(data_rows), path)
            prediction = task_root / "predictions.parquet"
            pq.write_table(pa.Table.from_pylist(predictions), prediction)
            checkpoint = task_root / "best.ckpt"
            checkpoint.write_bytes(b"checkpoint placeholder")
            (task_root / "execution_status.json").write_text(json.dumps({
                "status": "complete", "test_count_predictions": str(prediction),
                "best_val_checkpoint": str(checkpoint),
            }), encoding="utf-8")
            output = root / "posthoc"
            report = analyze(root, output, regimes=None, require_complete=True,
                             max_transcripts=None, seed=42, dry_run=False)
            self.assertEqual(report["n_test_transcripts"], 3)
            rows = pq.read_table(output / "correction_intervention_per_pair.parquet").to_pylist()
            self.assertEqual(len(rows), 3 * 2 * 3)
            self.assertEqual({row["intervention"] for row in rows},
                             {"correct", "gamma_one", "swapped"})
            self.assertTrue(all(row["delta_nb_nll_raw"] == 0 for row in rows
                                if row["intervention"] == "correct"))
            self.assertTrue(any(abs(row["delta_nb_nll_raw"]) > 1e-6 for row in rows
                                if row["intervention"] == "swapped"))
            self.assertTrue((output / "correction_intervention_summary.csv").is_file())
            with self.assertRaises(FileExistsError):
                analyze(root, output, regimes=None, require_complete=True,
                        max_transcripts=None, seed=42, dry_run=False)


if __name__ == "__main__":
    unittest.main()
