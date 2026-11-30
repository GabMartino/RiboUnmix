"""Contract tests for the post-hoc controlled-synthetic comparison."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from analyses.analyze_synthetic_controlled_studies import (
    _completed_tasks, analyze, profile_metrics,
)


def _parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ControlledStudiesAnalysisTests(unittest.TestCase):
    def test_profile_rmse_preserves_amplitude_and_constant_pcc_is_missing(self) -> None:
        pcc, rmse = profile_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]))
        self.assertTrue(np.isnan(pcc))
        self.assertAlmostEqual(rmse, np.sqrt(2 / 3))

    def test_loss_status_uses_its_own_output_field_names(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_id = "loss_task"
            task_root = root / "runs" / task_id
            task_root.mkdir(parents=True)
            paths = {name: task_root / name for name in ("model.ckpt", "test.parquet", "L.parquet")}
            for path in paths.values():
                path.write_bytes(b"fixture")
            _json(task_root / "execution_status.json", {
                "status": "complete", "selection_metric": "val_nb_nll_raw",
                "checkpoint": str(paths["model.ckpt"]),
                "test_predictions": str(paths["test.parquet"]),
                "common_test_L_profiles": str(paths["L.parquet"]),
            })
            tasks, audit = _completed_tasks(root, {"tasks": [
                {"task_id": task_id, "regime": "complementary", "loss_arm": "nb_only"}
            ]}, "loss")
            self.assertEqual(audit[0]["status"], "complete")
            self.assertEqual(tasks[0]["best_val_checkpoint"], str(paths["model.ckpt"]))
            self.assertEqual(tasks[0]["test_count_predictions"], str(paths["test.parquet"]))

    def test_partial_campaign_requires_explicit_flag_and_scores_same_ids(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            task_id = "synthetic_controlled_no_bias_full_original_seed42"
            task_root = source / "runs" / task_id
            gene_map = root / "gene_map.parquet"
            tids = ["tx1", "tx2"]
            _parquet(gene_map, [{"transcript_id": tid, "gene_id": f"gene_{tid}"} for tid in tids])
            _json(source / "transcript_split_manifest.json", {"common_test_ids": tids})
            _json(source / "experiment_manifest.json", {
                "study_id": "synthetic_controlled_bias_v1", "smoke_only": False,
                "nb2_alpha": 0.1, "source_paths": {"gene_map": str(gene_map)},
                "source_sha256": {"gene_map": hashlib.sha256(gene_map.read_bytes()).hexdigest()},
                "tasks": [
                    {"task_id": task_id, "arm": "full_original", "regime": "no_bias"},
                    {"task_id": "unfinished", "arm": "gamma_unity", "regime": "no_bias"},
                ],
            })
            q = [0.5, 1.0, 1.5]
            L_full = [0.5, 1.0, 1.5, 1.0]
            codon_ids = [3, 8, 11, 44]
            oracle_rows = [
                {"transcript_id": tid, "q_bar": q, "H": q,
                 "g_star_A": [0.0] * 3, "g_star_B": [0.0] * 3}
                for tid in tids
            ]
            _parquet(source / "data/no_bias/oracle.parquet", oracle_rows)
            count_rows = [
                {"id": tid, "ribo": [1.5, 2.5, 3.5, 0.0],
                 "ribo_cds_replicas": [[1, 2, 3, 0], [2, 3, 4, 0]],
                 "replica_ids": ["rep1", "rep2"]}
                for tid in tids
            ]
            for dataset in ("controlled_A", "controlled_B"):
                _parquet(source / "data/no_bias" / f"{dataset}.parquet", count_rows)
            L_path = task_root / "common_test_L_profiles.parquet"
            _parquet(L_path, [
                {"transcript_id": tid, "transcript_length": 4, "L_t": L_full,
                 "valid_position_mask": [True] * 4, "codon_ids": codon_ids,
                 "run_id": task_id}
                for tid in tids
            ])
            predictions = task_root / "predictions" / "test.parquet"
            _parquet(predictions, [
                {"transcript_id": tid, "dataset_id": d, "length": 4,
                 "mask": [True] * 4, "codon_ids": codon_ids, "L_bio": L_full,
                 "gamma": [1.0] * 4, "target": [1.5, 2.5, 3.5, 0.0],
                 "mu": [0.9375, 1.875, 2.8125, 1.875], "normalized_shape": L_full,
                 "scale_dt": 1.875, "log_sigma": [float(np.log(0.1))] * 4}
                for tid in tids for d in (0, 1)
            ])
            checkpoint = task_root / "checkpoints" / "val-loss-epoch=1.ckpt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"test fixture")
            _json(task_root / "execution_status.json", {
                "status": "complete", "best_val_checkpoint": str(checkpoint),
                "test_count_predictions": str(predictions),
                "common_test_L_profiles": str(L_path),
            })
            audit = analyze(source, None, root / "unused", allow_partial=False,
                            draws=100, seed=42, audit_only=True)
            self.assertEqual((audit["complete_tasks"], audit["requested_tasks"]), (1, 2))
            with self.assertRaisesRegex(RuntimeError, "incomplete campaigns"):
                analyze(source, None, root / "strict", allow_partial=False,
                        draws=100, seed=42, audit_only=False)
            output = root / "analysis"
            manifest = analyze(source, None, output, allow_partial=True,
                               draws=100, seed=42, audit_only=False)
            self.assertTrue(manifest["partial"])
            rows = pq.read_table(predictions).to_pylist()
            self.assertEqual(len(rows), 4)
            with (output / "per_transcript.csv").open(encoding="utf-8") as stream:
                lines = stream.readlines()
            self.assertEqual(len(lines), 3)
            self.assertTrue((output / "task_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
