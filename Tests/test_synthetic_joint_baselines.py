"""Tests for frozen-count joint and independent synthetic controls."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import copy
import json
import yaml

import pyarrow as pa
import pyarrow.parquet as pq

from run_synthetic_joint_baselines import (
    DEFAULT_DESIGN, baseline_config, build_plan, export_test_shapes, prepare,
)
from run_synthetic_controlled_bias import _hash_file


class SyntheticJointBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = {
            "name": "source", "experiment": {"dataset": ["controlled_A", "controlled_B"]},
            "split": {"master_dataset_universe": ["controlled_A", "controlled_B"]},
            "model": {"mean_correction": "learned", "mass_conservation": False,
                      "gamma_centering": {"mode": "fixed_reference",
                                          "dataset_constant_scale_gauge": "geometric_mean_one"}},
            "data": {"train_sampling_strategy": "transcript_grouped_multidataset_pairs",
                     "minimum_positive_datasets_per_transcript": 2},
            "prediction": {}, "paths": {"checkpoints": "old", "logs": "old", "results": "old"},
            "loss": {"consensus_raw_pcc_weight": 0.5},
        }

    def test_joint_arm_is_ungauged_and_keeps_full_objective(self) -> None:
        cfg = baseline_config(self.source, task_id="joint", task_root=Path("/tmp/joint"),
                              split_manifest=Path("/tmp/split.json"), arm="joint_ungauged")
        self.assertEqual(cfg["experiment"]["dataset"], ["controlled_A", "controlled_B"])
        self.assertEqual(cfg["model"]["gamma_centering"]["mode"], "disabled")
        self.assertEqual(cfg["model"]["mean_correction"], "learned")
        self.assertTrue(cfg["model"]["mass_conservation"])
        self.assertEqual(cfg["loss"], self.source["loss"])
        self.assertEqual(self.source["model"]["gamma_centering"]["mode"], "fixed_reference")

    def test_independent_arm_uses_singleton_compatible_sampler(self) -> None:
        cfg = baseline_config(self.source, task_id="ind_B", task_root=Path("/tmp/ind_B"),
                              split_manifest=Path("/tmp/split.json"), arm="independent_B")
        self.assertEqual(cfg["experiment"]["dataset"], ["controlled_B"])
        self.assertEqual(cfg["data"]["train_sampling_strategy"], "transcript_grouped_pairs")
        self.assertEqual(cfg["data"]["minimum_positive_datasets_per_transcript"], 1)
        self.assertEqual(cfg["model"]["mean_correction"], "unity")

    def test_shape_export_never_uses_internal_L_for_ungauged_joint(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            prediction = root / "prediction.parquet"
            rows = [
                {"transcript_id": "tx", "dataset_id": d, "length": 3,
                 "mask": [True] * 3, "codon_ids": [1, 2, 3],
                 "normalized_shape": shape, "L_bio": [0.5, 1.0, 1.5]}
                for d, shape in ((0, [0.75, 1.0, 1.25]), (1, [1.25, 1.0, 0.75]))
            ]
            pq.write_table(pa.Table.from_pylist(rows), prediction)
            output = root / "shapes.parquet"
            self.assertEqual(export_test_shapes(prediction, output, ["tx"], "joint", "joint_ungauged"), 2)
            exported = pq.read_table(output).to_pylist()
            self.assertEqual(exported[0]["shape"], rows[0]["normalized_shape"])
            self.assertNotEqual(exported[0]["shape"], rows[0]["L_bio"])
            rows[1]["codon_ids"] = [1, 9, 3]
            pq.write_table(pa.Table.from_pylist(rows), prediction)
            with self.assertRaisesRegex(ValueError, "support differs"):
                export_test_shapes(prediction, output, ["tx"], "joint", "joint_ungauged")

    def test_preparation_clones_frozen_source_without_regenerating_counts(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root, output_root = root / "source", root / "baseline"
            source_root.mkdir()
            encoding = source_root / "encoding.yaml"
            encoding.write_text("controlled_A: 0\ncontrolled_B: 1\n")
            split_path = source_root / "transcript_split_manifest.json"
            tasks, config_hashes, data_hashes = [], {}, {}
            split = {"panel_train_eligible_ids": {}, "common_validation_ids": ["val"],
                     "common_test_ids": ["test"], "fold_id_hashes": {"train": "a", "validation": "b", "test": "c"}}
            source_config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/config_ribounmix_synthetic.yaml")
                                           .read_text(encoding="utf-8"))
            for regime in ("no_bias", "complementary", "partial_cancellation", "common_artifact"):
                task_id = f"synthetic_controlled_{regime}_full_original_seed42"
                task = {"task_id": task_id, "regime": regime, "arm": "full_original"}
                tasks.append(task)
                split["panel_train_eligible_ids"][task_id] = ["train"]
                cfg = copy.deepcopy(source_config)
                cfg["name"] = task_id
                cfg["experiment"].update(dataset=["controlled_A", "controlled_B"], seed=42)
                cfg["model"].update(mean_correction="learned", mass_conservation=False,
                                    alpha_mode="fixed", fixed_alpha=0.1)
                cfg["loss"].update(experiment_mode="fixed_alpha", nb_mean_gradient_beta=0.0,
                                   sample_reduction="transcript_balanced")
                cfg["split"].update(external_manifest=str(split_path), external_panel_name=task_id)
                cfg["paths"]["encodings"] = {"datasets": str(encoding)}
                cfg["dataset_config"] = {"dataset_path": {}}
                for dataset in ("controlled_A", "controlled_B"):
                    relative = f"data/{regime}/{dataset}.parquet"
                    path = source_root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(f"{regime}/{dataset}".encode())
                    cfg["dataset_config"]["dataset_path"][dataset] = str(path)
                    data_hashes[relative] = _hash_file(path)
                config_path = source_root / "runs" / task_id / "config.yaml"
                config_path.parent.mkdir(parents=True)
                config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                config_hashes[task_id] = _hash_file(config_path)
            split_path.write_text(json.dumps(split))
            (source_root / "experiment_manifest.json").write_text(json.dumps({
                "study_id": "synthetic_controlled_bias_v1", "smoke_only": False,
                "training_seed": 42, "nb2_alpha": 0.1,
                "tasks": tasks, "config_sha256": config_hashes,
                "generated_data_sha256": data_hashes,
                "code_sha256": {"run_synthetic_controlled_bias.py": _hash_file(
                    Path(__file__).resolve().parents[1] / "run_synthetic_controlled_bias.py")},
            }))
            plan, configs, new_split = build_plan(source_root, output_root, DEFAULT_DESIGN)
            self.assertEqual(len(plan["tasks"]), 12)
            self.assertEqual(len(configs), 12)
            self.assertEqual(len(new_split["panels"]), 12)
            prepare(source_root, output_root, DEFAULT_DESIGN, dry_run=False)
            self.assertTrue((output_root / "experiment_manifest.json").is_file())
            self.assertEqual(_hash_file(source_root / "data/no_bias/controlled_A.parquet"),
                             data_hashes["data/no_bias/controlled_A.parquet"])


if __name__ == "__main__":
    unittest.main()
