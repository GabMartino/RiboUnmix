"""Contract checks for the controlled synthetic loss-ablation launcher."""
from __future__ import annotations

import copy
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from run_synthetic_loss_ablation import (
    DEFAULT_DESIGN,
    ARMS,
    ablated_config,
    build_plan,
    load_design,
    prepare,
    validate_source_config,
)
from run_synthetic_controlled_bias import _hash_file


class SyntheticLossAblationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.design = load_design(DEFAULT_DESIGN)
        self.source_task = {
            "task_id": "synthetic_controlled_complementary_full_original_seed42",
            "arm": "full_original",
        }
        self.source = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "config/config_ribounmix_synthetic.yaml")
            .read_text(encoding="utf-8")
        )
        self.source["name"] = self.source_task["task_id"]
        self.source["experiment"]["dataset"] = ["controlled_A", "controlled_B"]
        self.source["model"].update(
            mean_correction="learned", mass_conservation=False, alpha_mode="fixed"
        )
        self.source["loss"].update(
            experiment_mode="fixed_alpha", nb_mean_gradient_beta=0.0,
            sample_reduction="transcript_balanced",
        )

    def test_default_matrix_and_common_validation_score(self) -> None:
        self.assertEqual(self.design["selection_metric"], "val_nb_nll_raw")
        self.assertEqual(len(self.design["regimes"]) * len(ARMS), 8)
        self.assertEqual(self.design["arms"]["nb_only"], {"raw_pcc": 0.0, "vst_pcc": 0.0})
        self.assertEqual(self.design["arms"]["full"], {"raw_pcc": 0.5, "vst_pcc": 0.5})

    def test_loss_arms_reuse_source_data_split_and_model(self) -> None:
        validate_source_config(self.source, self.source_task, 42)
        original = copy.deepcopy(self.source)
        with TemporaryDirectory() as temporary:
            configs = {}
            for arm in ARMS:
                configs[arm] = ablated_config(
                    self.source,
                    task_id=f"loss_{arm}",
                    task_root=Path(temporary) / arm,
                    source_task_id=self.source_task["task_id"],
                    design=self.design,
                    arm=arm,
                )
        self.assertEqual(self.source, original)
        for arm, cfg in configs.items():
            self.assertEqual(cfg["experiment"]["dataset"], ["controlled_A", "controlled_B"])
            self.assertEqual(cfg["experiment"]["seed"], 42)
            self.assertEqual(cfg["split"]["external_panel_name"], self.source_task["task_id"])
            self.assertEqual(cfg["model"]["alpha_mode"], "fixed")
            self.assertEqual(cfg["loss"]["experiment_mode"], "fixed_alpha")
            self.assertEqual(cfg["model"]["mean_correction"], "learned")
            self.assertEqual(cfg["optim"]["scheduler"]["monitor"], "val_nb_nll_raw")
            self.assertEqual(cfg["callbacks"]["best_validation_monitor"], "val_nb_nll_raw")
            self.assertEqual(cfg["loss"]["replica_nb_weight"], 1.0)
            self.assertEqual(cfg["loss"]["consensus_raw_pcc_weight"],
                             self.design["arms"][arm]["raw_pcc"])
            self.assertEqual(cfg["loss"]["consensus_nb_vst_pcc_weight"],
                             self.design["arms"][arm]["vst_pcc"])

    def test_incompatible_source_is_rejected(self) -> None:
        bad = copy.deepcopy(self.source)
        bad["model"]["alpha_mode"] = "learned"
        with self.assertRaisesRegex(ValueError, "fixed_alpha"):
            validate_source_config(bad, self.source_task, 42)

    def test_preparation_freezes_eight_tasks_without_changing_counts(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root = root / "controlled"
            output_root = root / "loss"
            source_root.mkdir()
            sequence_path = source_root / "sequences.parquet"
            sequence_path.write_bytes(b"fixed master sequence bytes")
            encoding_path = source_root / "encoding.yaml"
            encoding_path.write_text("controlled_A: 0\ncontrolled_B: 1\n")
            split_path = source_root / "transcript_split_manifest.json"
            source_tasks = []
            config_hashes = {}
            data_hashes = {}
            split = {
                "panels": {}, "panel_train_eligible_ids": {},
                "common_validation_ids": ["val"], "common_test_ids": ["test"],
            }
            for regime in self.design["regimes"]:
                task_id = f"synthetic_controlled_{regime}_full_original_seed42"
                config_path = source_root / "runs" / task_id / "config.yaml"
                config_path.parent.mkdir(parents=True)
                cfg = copy.deepcopy(self.source)
                cfg["name"] = task_id
                cfg["dataset_config"] = {"dataset_path": {}}
                cfg["split"] = {"external_manifest": str(split_path),
                                "external_panel_name": task_id}
                cfg["paths"]["sequences_path"] = str(sequence_path)
                cfg["paths"]["encodings"] = {"datasets": str(encoding_path)}
                for dataset in ("controlled_A", "controlled_B"):
                    relative = f"data/{regime}/{dataset}.parquet"
                    data_path = source_root / relative
                    data_path.parent.mkdir(parents=True, exist_ok=True)
                    data_path.write_bytes(f"{regime}:{dataset}".encode())
                    cfg["dataset_config"]["dataset_path"][dataset] = str(data_path)
                    data_hashes[relative] = _hash_file(data_path)
                config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                config_hashes[task_id] = _hash_file(config_path)
                source_tasks.append({"task_id": task_id, "arm": "full_original",
                                     "regime": regime, "config": str(config_path)})
                split["panels"][task_id] = ["controlled_A", "controlled_B"]
                split["panel_train_eligible_ids"][task_id] = ["train"]
            split_path.write_text(json.dumps(split))
            (source_root / "experiment_manifest.json").write_text(json.dumps({
                "study_id": "synthetic_controlled_bias_v1", "smoke_only": False,
                "training_seed": 42, "nb2_alpha": 0.1, "tasks": source_tasks,
                "config_sha256": config_hashes,
                "generated_data_sha256": data_hashes,
                "source_paths": {"sequences": str(sequence_path)},
                "source_sha256": {"sequences": _hash_file(sequence_path)},
                "code_sha256": {"run_synthetic_controlled_bias.py": _hash_file(
                    Path(__file__).resolve().parents[1] / "run_synthetic_controlled_bias.py")},
            }))
            plan, configs = build_plan(source_root, output_root, DEFAULT_DESIGN)
            self.assertEqual(len(plan["tasks"]), 8)
            self.assertEqual(len(configs), 8)
            with redirect_stdout(StringIO()):
                prepare(source_root, output_root, DEFAULT_DESIGN, dry_run=True)
            self.assertFalse(output_root.exists())
            with redirect_stdout(StringIO()):
                prepare(source_root, output_root, DEFAULT_DESIGN, dry_run=False)
            self.assertTrue((output_root / "experiment_manifest.json").is_file())
            self.assertEqual(_hash_file(source_root / "data/complementary/controlled_A.parquet"),
                             data_hashes["data/complementary/controlled_A.parquet"])


if __name__ == "__main__":
    unittest.main()
