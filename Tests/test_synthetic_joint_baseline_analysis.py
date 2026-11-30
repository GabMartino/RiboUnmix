"""Algebra and matched-cohort tests for synthetic joint-baseline analysis."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from analyses.analyze_synthetic_joint_baselines import analyze, geometric_aggregate


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


class JointBaselineAnalysisTests(unittest.TestCase):
    def test_geometric_aggregate_is_mean_one_and_does_not_use_counts(self) -> None:
        a = np.array([0.5, 1.0, 1.5])
        b = np.array([1.5, 1.0, 0.5])
        result = geometric_aggregate(a, b)
        np.testing.assert_allclose(result, np.sqrt(a * b) / np.sqrt(a * b).mean())
        self.assertAlmostEqual(float(result.mean()), 1.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            geometric_aggregate(a, np.array([1.0, 0.0, 2.0]))

    def test_complete_fixture_produces_four_matched_methods(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, baseline = root / "source", root / "baseline"
            tids = ("tx1", "tx2")
            q = [0.5, 1.0, 1.5]
            L_full = [0.5, 1.0, 1.5, 1.0]
            codon_ids = [1, 5, 9, 44]
            gene_map = root / "genes.parquet"
            _parquet(gene_map, [{"transcript_id": tid, "gene_id": f"gene_{tid}"} for tid in tids])
            _write_json(source / "transcript_split_manifest.json", {"common_test_ids": tids})
            source_tasks = [
                {"task_id": f"source_{arm}", "regime": "complementary", "arm": arm}
                for arm in ("full_normalized", "gamma_unity")
            ]
            _write_json(source / "experiment_manifest.json", {
                "study_id": "synthetic_controlled_bias_v1", "tasks": source_tasks,
                "source_paths": {"gene_map": str(gene_map)}, "nb2_alpha": 0.1,
                "source_sha256": {"gene_map": hashlib.sha256(gene_map.read_bytes()).hexdigest()},
            })
            source_hash = hashlib.sha256((source / "experiment_manifest.json").read_bytes()).hexdigest()
            split_hash = hashlib.sha256((source / "transcript_split_manifest.json").read_bytes()).hexdigest()
            baseline_tasks = [
                {"task_id": f"baseline_{arm}", "regime": "complementary", "arm": arm}
                for arm in ("joint_ungauged", "independent_A", "independent_B")
            ]
            _write_json(baseline / "experiment_manifest.json", {
                "study_id": "synthetic_joint_baselines_v1", "tasks": baseline_tasks,
                "source_manifest_sha256": source_hash, "source_split_sha256": split_hash,
            })
            _parquet(source / "data/complementary/oracle.parquet", [
                {"transcript_id": tid, "q_bar": q, "H": q,
                 "g_star_A": [0.0] * 3, "g_star_B": [0.0] * 3}
                for tid in tids
            ])
            raw = [{"id": tid, "ribo": [1.5, 2.5, 3.5, 0.0],
                    "ribo_cds_replicas": [[1, 2, 3, 0], [2, 3, 4, 0]],
                    "replica_ids": ["rep1", "rep2"]} for tid in tids]
            for dataset in ("controlled_A", "controlled_B"):
                _parquet(source / "data/complementary" / f"{dataset}.parquet", raw)
            for task in source_tasks:
                task_root = source / "runs" / task["task_id"]
                shared = task_root / "L.parquet"
                predictions = task_root / "predictions.parquet"
                _parquet(shared, [
                    {"transcript_id": tid, "transcript_length": 4, "L_t": L_full,
                     "valid_position_mask": [True] * 4, "codon_ids": codon_ids,
                     "run_id": task["task_id"]}
                    for tid in tids
                ])
                _parquet(predictions, [
                    {"transcript_id": tid, "dataset_id": d, "length": 4,
                     "mask": [True] * 4, "codon_ids": codon_ids,
                     "normalized_shape": L_full}
                    for tid in tids for d in (0, 1)
                ])
                _write_json(task_root / "execution_status.json", {
                    "status": "complete", "test_count_predictions": str(predictions),
                    "common_test_L_profiles": str(shared),
                })
            for task in baseline_tasks:
                task_root = baseline / "runs" / task["task_id"]
                shapes = task_root / "shapes.parquet"
                arm = task["arm"]
                datasets = (0, 1) if arm == "joint_ungauged" else (0,) if arm == "independent_A" else (1,)
                _parquet(shapes, [
                    {"transcript_id": tid, "dataset_id": d, "length": 4,
                     "mask": [True] * 4, "codon_ids": codon_ids,
                     "shape": [0.75, 1.0, 1.25, 1.0] if d == 0 else [1.25, 1.0, 0.75, 1.0],
                     "task_id": task["task_id"]}
                    for tid in tids for d in datasets
                ])
                _write_json(task_root / "execution_status.json", {
                    "status": "complete", "test_shapes": str(shapes),
                })
            output = root / "analysis"
            manifest = analyze(source, baseline, output, allow_partial=False,
                               audit_only=False, draws=100, seed=42)
            self.assertFalse(manifest["partial"])
            with (output / "per_transcript.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual({row["method"] for row in rows}, {
                "RiboUnmix_normalized", "pooled_gamma_one",
                "ungauged_joint_aggregate", "independent_aggregate",
            })
            self.assertTrue((output / "paired_contrasts.csv").is_file())


if __name__ == "__main__":
    unittest.main()
