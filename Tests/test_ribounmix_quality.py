"""No-truth QC, matched comparisons, centering and zero-retention contracts."""
from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from Tests.test_ribounmix import model_fixture
from analyses.analyze_ribounmix_tasep_quality import mean_one, pooling_metrics, profile_metrics
from run_ribounmix_experiments import load_training_config
from run_ribounmix_tasep_quality import build_plan, task_config, ROOT, DEFAULT_DESIGN, convert_and_score, inspect_source_and_score
from Utils.ribounmix_quality import component_score_table, observable_qc, score_reference
from Utils.ribounmix_tasep_data import TasepCaptureDataModule
from Models.RiboUnmixLightningModule import transcript_mean


class QualityTests(unittest.TestCase):
    def test_uses_score_spacings_not_aggregate_rank(self):
        table = pd.DataFrame({"dataset": ["a", "b"], "quality_rank_score": [10, 100], "quality_rank": [99, 1]})
        pi = score_reference(table, ["a", "b"])
        self.assertAlmostEqual(pi["a"], 10 / 11)
        self.assertAlmostEqual(pi["b"], 1 / 11)
        table["quality_rank"] = [1, 2]
        self.assertEqual(pi, score_reference(table, ["a", "b"]))

    def test_invalid_scores_and_names_fail_closed(self):
        for scores in ([0, 1], [np.nan, 1], [-1, 1]):
            with self.assertRaises(ValueError):
                score_reference(pd.DataFrame({"dataset": ["a", "b"], "quality_rank_score": scores}), ["a", "b"])
        with self.assertRaises(ValueError):
            score_reference(pd.DataFrame({"dataset": ["a"], "quality_rank_score": [1]}), ["a", "missing"])

    def test_only_training_counts_affect_components(self):
        masks = {"train": np.ones(4, bool)}
        a, b = np.array([0, 2, 8, 4]), np.array([0, 3, 6, 5])
        rows = [("train", a, b), ("test", a, b)]
        before = observable_qc(iter(rows), {"train"}, masks)
        after = observable_qc(iter([rows[0], ("test", a * 999, b * 999)]), {"train"}, masks)
        self.assertEqual(before, after)
        self.assertAlmostEqual(before["depth"], 3.5)
        self.assertEqual(before["training_transcripts"], 1)

    def test_all_zero_pairs_and_undefined_correlations_are_explicit(self):
        x = np.zeros(4)
        metrics = observable_qc(iter([("t", x, x)]), {"t"}, {"t": np.ones(4, bool)})
        self.assertEqual(metrics["zero_fraction"], 1)
        self.assertEqual(metrics["replicate_agreement"], -1)
        self.assertEqual(metrics["valid_replica_pcc_fraction"], 0)
        self.assertEqual(metrics["all_zero_pair_fraction"], 1)

    def test_scores_are_sums_of_component_ranks_separately_per_depth(self):
        table = component_score_table([
            {"dataset": n, "exposure": d, "depth": v, "transcript_support": v,
             "replicate_agreement": v} for d in [0.25, 20] for n, v in [("a", 1), ("b", 0)]])
        self.assertEqual(table.quality_rank_score.tolist(), [3, 6, 3, 6])
        self.assertEqual(table.rank_component_count.tolist(), [3] * 4)

    def test_converting_zero_pairs_does_not_filter_or_resample(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "source.parquet", Path(tmp) / "converted.parquet"
            pq.write_table(pa.Table.from_pylist([
                {"transcript_id": "t", "sample": sample, "rib_profile": [0., 0., 0., 0.]}
                for sample in ["x_rep1", "x_rep2", "mean"]]), source)
            checks, qc = convert_and_score(source, dest, {"t"}, {"t"}, {"t": 4}, {"t": np.ones(4, bool)}, 10)
            self.assertEqual(checks["all_zero_pairs"], 1)
            self.assertFalse(checks["resampled_counts"])
            self.assertEqual(pq.read_table(dest).num_rows, 1)
            self.assertEqual(qc["training_transcripts"], 1)
            direct_checks, direct_qc = inspect_source_and_score(
                source, None, {"t"}, {"t"}, {"t": 4}, {"t": np.ones(4, bool)}, 10)
            self.assertEqual(direct_checks, checks)
            self.assertEqual(direct_qc, qc)

    def test_zero_safe_loader_retains_every_pair_in_every_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_training_config(ROOT / "config/config_ribounmix_tasep.yaml")
            cfg["data"].update(num_workers=0, predict_num_workers=0, batch_size=1)
            cfg["experiment"]["dataset"] = ["a", "b"]
            cfg["paths"]["encodings"] = {k: str(ROOT / v) for k, v in cfg["paths"]["encodings"].items()}
            cfg["paths"]["encodings"]["datasets"] = str(root / "encoding.yaml")
            (root / "encoding.yaml").write_text(yaml.safe_dump({"a": 0, "b": 1}))
            folds = {"train": ["t"], "validation": ["v"], "test": ["z"]}
            ids = ["t", "v", "z"]
            pq.write_table(pa.Table.from_pylist([{"transcript_id": tid, "codons": ["AAA"] * 17,
                                                  "conserved_stalling_sites": []} for tid in ids]), root / "sequences.parquet")
            cfg["paths"]["sequences_path"] = str(root / "sequences.parquet")
            cfg["dataset_config"] = {"dataset_path": {}}
            source_paths = {}
            for name in ("a", "b"):
                y = [0] * 17 if name == "a" else [1] * 17
                path = root / f"{name}.parquet"
                pq.write_table(pa.Table.from_pylist([{"id": tid, "ribo": y, "ribo_cds_replicas": [y, y]}
                                                     for tid in ids]), path)
                cfg["dataset_config"]["dataset_path"][name] = str(path)
                source = root / f"{name}_source.parquet"
                pq.write_table(pa.Table.from_pylist([
                    {"transcript_id": tid, "sample": sample, "rib_profile": y}
                    for tid in ids for sample in (f"{name}_rep1", f"{name}_rep2", "mean")]), source)
                source_paths[name] = str(source)
            dm = TasepCaptureDataModule(cfg, folds)
            dm.setup("fit")
            direct_cfg = copy.deepcopy(cfg)
            direct_cfg["dataset_config"]["dataset_path"] = source_paths
            direct_cfg["v2_data"]["count_format"] = "source_triplets"
            direct = TasepCaptureDataModule(direct_cfg, folds)
            direct.setup("fit")
            for tid in ids:
                for name in ("a", "b"):
                    np.testing.assert_array_equal(
                        dm.datasets["train"].data_records["ribo_profiles"][tid][name],
                        direct.datasets["train"].data_records["ribo_profiles"][tid][name])
                    np.testing.assert_array_equal(
                        dm.datasets["train"].data_records["ribo_replicas"][tid][name],
                        direct.datasets["train"].data_records["ribo_replicas"][tid][name])
            self.assertTrue(all(len(dataset) == 2 for dataset in dm.datasets.values()))
            batch = next(iter(dm.train_dataloader()))
            self.assertEqual(len(batch[1]), 2)
            self.assertTrue(bool((batch[3].sum(1) == 0).any()))
            torch.testing.assert_close(batch[8], torch.ones(2))
            dm.num_workers = 2
            self.assertEqual(dm.train_dataloader().num_workers, 2)
            self.assertEqual(dm.val_dataloader().num_workers, 2)
            self.assertEqual(dm.predict_dataloader().num_workers, 0)
            self.assertEqual(len(next(iter(dm.train_dataloader()))[1]), 2)
            self.assertEqual(len(next(iter(dm.val_dataloader()))[1]), 2)

    def test_direct_source_pooling_matches_prepared_pooling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 17
            truth = [{"transcript_id": "t", "gene_id": "g",
                      "K": [1.0] * n, "q_bar": [1.0] * n,
                      "profile_mask": [True] * n}]
            pq.write_table(pa.Table.from_pylist(truth), root / "evaluation_truth.parquet")
            source_paths = {}
            for name, site in (("a", 4), ("b", 7)):
                first, second = [0] * n, [0] * n
                first[site], second[site] = 2, 4
                source = root / f"{name}_source.parquet"
                source_paths[name] = str(source)
                pq.write_table(pa.Table.from_pylist([
                    {"transcript_id": "t", "sample": sample, "rib_profile": values}
                    for sample, values in ((f"{name}_rep1", first), (f"{name}_rep2", second),
                                           ("mean", [(a + b) / 2 for a, b in zip(first, second)]))]), source)
                prepared = root / "data" / "2_per_codon" / f"{name}.parquet"
                convert_and_score(source, prepared, {"t"}, {"t"}, {"t": n},
                                  {"t": np.ones(n, bool)}, 10)
            task = {"task_id": "pool", "panel": "test", "depth": 2.0,
                    "arm": "pool_equal", "datasets": ["a", "b"],
                    "reference_weights": {"a": .5, "b": .5}}
            prepared_result = pooling_metrics(root, task)
            task["count_storage"] = "source_triplets"
            config_path = root / "runs" / "pool" / "config.yaml"
            config_path.parent.mkdir(parents=True)
            config_path.write_text(yaml.safe_dump({"v2_data": {"count_format": "source_triplets"},
                                                    "dataset_config": {"dataset_path": source_paths}}))
            pd.testing.assert_frame_equal(prepared_result, pooling_metrics(root, task))

    def test_execution_chunks_reconstruct_logical_batches_of_32_transcripts(self):
        """Exercise real collation, complete panels, and the final partial batch."""
        for dataset_count in (4, 16):
            with self.subTest(datasets=dataset_count), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = load_training_config(ROOT / "config/config_ribounmix_tasep.yaml")
                cfg["data"].update(num_workers=0, predict_num_workers=0)
                names = [f"library_{i}" for i in range(dataset_count)]
                cfg["experiment"]["dataset"] = names
                cfg["paths"]["encodings"] = {k: str(ROOT / v) for k, v in cfg["paths"]["encodings"].items()}
                cfg["paths"]["encodings"]["datasets"] = str(root / "encoding.yaml")
                (root / "encoding.yaml").write_text(yaml.safe_dump(dict(zip(names, range(dataset_count), strict=True))))
                folds = {"train": [f"t{i:02d}" for i in range(33)], "validation": ["v"], "test": ["z"]}
                ids = sum(folds.values(), [])
                pq.write_table(pa.Table.from_pylist([
                    {"transcript_id": tid, "codons": ["AAA"] * 17, "conserved_stalling_sites": []}
                    for tid in ids]), root / "sequences.parquet")
                cfg["paths"]["sequences_path"] = str(root / "sequences.parquet")
                cfg["dataset_config"] = {"dataset_path": {}}
                for name in names:
                    path = root / f"{name}.parquet"
                    pq.write_table(pa.Table.from_pylist([
                        {"id": tid, "ribo": [1.] * 17, "ribo_cds_replicas": [[0] * 17, [2] * 17]}
                        for tid in ids]), path)
                    cfg["dataset_config"]["dataset_path"][name] = str(path)
                dm = TasepCaptureDataModule(cfg, folds)
                dm.setup("fit")
                preview = dm.preview_train_grouped_batch_statistics()
                self.assertEqual(preview.number_of_microbatches, 2)
                self.assertEqual(
                    sorted(preview.unique_transcripts_per_microbatch), [1, 32]
                )
                batches = list(dm.train_dataloader())
                self.assertEqual(set().union(*(set(b[1]) for b in batches)), set(folds["train"]))
                by_logical_batch = {}
                for batch in batches:
                    transcript_count = len(set(batch[1]))
                    self.assertEqual(len(batch[1]), transcript_count * dataset_count)
                    self.assertEqual(set(Counter(batch[1]).values()), {dataset_count})
                    self.assertEqual(int(batch[2].batch_sizes[0]), transcript_count)
                    self.assertEqual(tuple(batch[-4].shape), (transcript_count * dataset_count, 2, 17))
                    self.assertTrue(bool(batch[-3].all()))
                    self.assertTrue(all(v == transcript_count for v in Counter(batch[0].tolist()).values()))
                    execution = batch[-1]
                    self.assertIsNotNone(execution)
                    self.assertEqual(execution["execution_group_count"], transcript_count)
                    by_logical_batch.setdefault(execution["logical_batch_index"], []).append(execution)
                self.assertEqual(sorted(v[0]["logical_group_count"] for v in by_logical_batch.values()), [1, 32])
                for chunks in by_logical_batch.values():
                    expected = chunks[0]["execution_chunk_count"]
                    self.assertEqual(sorted(c["execution_chunk_index"] for c in chunks), list(range(expected)))
                    self.assertEqual(sum(c["execution_group_count"] for c in chunks),
                                     chunks[0]["logical_group_count"])


class ModelAndPlanTests(unittest.TestCase):
    def test_execution_chunk_weighting_reconstructs_logical_gradient(self):
        values = torch.tensor([1.0, 3.0, 5.0, 9.0, 2.0, 8.0], requires_grad=True)
        weights = torch.tensor([1.0, 2.0, 3.0, 1.0, 4.0, 2.0])
        groups = torch.tensor([0, 0, 0, 1, 1, 1])
        full = transcript_mean(values, groups, weights)
        full.backward()
        expected = values.grad.detach().clone()
        values.grad.zero_()
        chunks = []
        for group in (0, 1):
            keep = groups == group
            # One transcript in this chunk out of two in the logical batch.
            chunks.append(0.5 * transcript_mean(
                values[keep], torch.zeros(3, dtype=torch.long), weights[keep]
            ))
        reconstructed = sum(chunks)
        reconstructed.backward()
        torch.testing.assert_close(reconstructed, full)
        torch.testing.assert_close(values.grad, expected)

    def test_every_neural_arm_uses_logical_32_with_memory_only_splitting(self):
        design = yaml.safe_load(DEFAULT_DESIGN.read_text())
        generator = yaml.safe_load((ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/capture_design.yaml").read_text())
        root = Path("/tmp/v2-score-plan-b32")
        tasks, encoding = build_plan(design, root, generator)
        base = load_training_config(ROOT / "config/config_ribounmix_tasep.yaml")
        self.assertEqual(base["data"]["batch_size"], 32)
        self.assertEqual(base["trainer"]["accumulate_grad_batches"], 1)
        for task in tasks:
            if task["kind"] != "training":
                continue
            task["reference_weights"] = {n: 1 / len(task["datasets"]) for n in task["datasets"]}
            cfg = task_config(base, design, root, task, encoding)
            self.assertEqual(cfg["v2_data"]["count_format"], "source_triplets")
            self.assertTrue(all("Synthetic_realistic_tasep_capture_data/exposure_" in path
                                for path in cfg["dataset_config"]["dataset_path"].values()))
            self.assertEqual(cfg["data"]["batch_size"], 32)
            self.assertEqual(cfg["trainer"]["accumulate_grad_batches"], 1)
            self.assertTrue(cfg["training"]["execution_microbatching"]["enabled"])
            self.assertEqual(cfg["training"]["execution_microbatching"], design["execution_microbatching"])
            grouped = cfg["training"]["grouped_optimizer_batch"]
            self.assertTrue(grouped["enabled"])
            self.assertEqual(grouped["target_unique_transcripts_per_optimizer_step"], 32)
            self.assertTrue(grouped["auto_accumulate_grad_batches"])
            self.assertEqual(grouped["accumulation_statistic"], "median")
            self.assertEqual(grouped["max_accumulate_grad_batches"], 32)

    def test_primary_design_rejects_silent_batch_size_reductions(self):
        design = yaml.safe_load(DEFAULT_DESIGN.read_text())
        generator = yaml.safe_load((ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/capture_design.yaml").read_text())
        for size in (None, True, 1, 4, 16, 32.0):
            with self.subTest(batch_size=size), self.assertRaisesRegex(ValueError, "32 distinct transcripts"):
                build_plan(dict(design, batch_size=size), Path("/tmp/v2-score-plan"), generator)

    def test_seven_arm_design_has_75_fits_and_30_pooling_tasks(self):
        design = yaml.safe_load(DEFAULT_DESIGN.read_text())
        generator = yaml.safe_load((ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/capture_design.yaml").read_text())
        tasks, encoding = build_plan(design, Path("/tmp/v2-score-plan"), generator)
        self.assertEqual(len(tasks), 105)
        self.assertEqual(sum(t["kind"] == "training" for t in tasks), 75)
        self.assertEqual(len(encoding), 16)
        self.assertEqual(len({t["task_id"] for t in tasks}), 105)
        self.assertTrue(all(t["arm"] != "shared_gamma" for t in tasks))
        # The first four tasks are the all-16 E=20 amplitude pilot.
        self.assertEqual({(t["panel"], t["depth"]) for t in tasks[:4]}, {("all_sixteen", 20.0)})
        self.assertEqual({t["arm"] for t in tasks[:4]}, {"normalized_unity", "predicted_unity",
                                                       "normalized_gamma_equal", "predicted_gamma_equal"})

    def test_normalized_and_predicted_arms_only_change_count_scale(self):
        design = yaml.safe_load(DEFAULT_DESIGN.read_text())
        generator = yaml.safe_load((ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/capture_design.yaml").read_text())
        root = Path("/tmp/v2-score-plan")
        tasks, encoding = build_plan(design, root, generator)
        base = load_training_config(ROOT / "config/config_ribounmix_tasep.yaml")
        cell = {t["arm"]: t for t in tasks if t["panel"] == "all_sixteen" and t["depth"] == 20}
        for correction in ("unity", "gamma_equal"):
            configs = []
            for scale in ("normalized", "predicted"):
                task = copy.deepcopy(cell[f"{scale}_{correction}"])
                task["reference_weights"] = {n: 1 / len(task["datasets"]) for n in task["datasets"]}
                cfg = task_config(base, design, root, task, encoding)
                self.assertEqual(cfg["model"]["v2"].pop("amplitude_mode"),
                                 "observed_mean_normalized" if scale == "normalized" else "predicted")
                # Pure NB-only objective in both arms.
                self.assertEqual((cfg["loss"]["consensus_raw_pcc_weight"], cfg["loss"]["consensus_nb_vst_pcc_weight"],
                                  cfg["loss"]["nb_sequence_reduction"]), (0.0, 0.0, "length_tempered"))
                self.assertEqual((cfg["optim"]["weight_decay_bio"], cfg["optim"]["weight_decay_rest"]), (0.01, 0.01))
                cfg.pop("name"); cfg.pop("v2_quality")
                for key in ("logs", "checkpoints", "results"):
                    cfg["paths"].pop(key)
                configs.append(cfg)
            self.assertEqual(configs[0], configs[1])

    def test_equal_and_score_neural_arms_only_change_reference(self):
        design = yaml.safe_load(DEFAULT_DESIGN.read_text())
        generator = yaml.safe_load((ROOT / "Datasets/Synthetic_realistic_tasep_capture_data/capture_design.yaml").read_text())
        root = Path("/tmp/v2-score-plan")
        tasks, encoding = build_plan(design, root, generator)
        pair = [t for t in tasks if t["panel"] == "all_sixteen" and t["depth"] == 20 and t["arm"] in
                {"predicted_gamma_equal", "predicted_gamma_score"}]
        base = load_training_config(ROOT / "config/config_ribounmix_tasep.yaml")
        configs = []
        for task in pair:
            task = copy.deepcopy(task)
            raw = np.arange(1, len(task["datasets"]) + 1, dtype=float)
            values = raw / raw.sum() if task["arm"].endswith("score") else np.ones(len(raw)) / len(raw)
            task["reference_weights"] = dict(zip(task["datasets"], map(float, values), strict=True))
            cfg = task_config(base, design, root, task, encoding)
            self.assertEqual(cfg["model"]["v2"]["amplitude_mode"], "predicted")
            self.assertFalse(cfg["model"]["mass_conservation"])
            self.assertNotIn("shared_technical", cfg["model"]["v2"])
            cfg.pop("name"); cfg.pop("v2_quality")
            for key in ("logs", "checkpoints", "results"):
                cfg["paths"].pop(key)
            cfg["model"]["gamma_centering"]["reference"].pop("explicit_weights")
            configs.append(cfg)
        self.assertEqual(configs[0], configs[1])

    def test_nonuniform_pi_centering_and_free_totals(self):
        _, model, batch = model_fixture(amplitude_mode="predicted", biological_architecture="linear_features", relative_architecture="linear_features")
        torch.set_num_threads(1)
        with torch.no_grad():
            model.gamma_reference_weights.copy_(torch.tensor([0.8, 0.2], dtype=torch.float64))
            model.relative_linear.weight.copy_(torch.tensor([[0.8, -0.4], [-0.2, 0.1]]))
        mu, _, extra = model(**batch, exposure=torch.ones(2, 1) * 20)
        # Arithmetic gauge (tau=1): 0.8 * gamma[0] + 0.2 * gamma[1] == 1 pointwise
        gamma = extra["gamma"]
        torch.testing.assert_close(0.8 * gamma[0] + 0.2 * gamma[1], torch.ones(8), rtol=0, atol=1e-6)
        c = extra["log_gamma_centered_logit"]
        torch.testing.assert_close(0.8 * c[0] + 0.2 * c[1], torch.zeros(8), rtol=0, atol=1e-6)
        torch.testing.assert_close(c.mean(1), torch.zeros(2), rtol=0, atol=1e-6)
        # Power-mean gauge (tau=2): 0.8 * gamma[0]^2 + 0.2 * gamma[1]^2 == 1 pointwise
        _, pm_model, pm_batch = model_fixture(
            amplitude_mode="predicted",
            biological_architecture="linear_features",
            relative_architecture="linear_features",
            reference_gauge="power_mean",
            reference_power_tau=2.0,
        )
        with torch.no_grad():
            pm_model.gamma_reference_weights.copy_(torch.tensor([0.8, 0.2], dtype=torch.float64))
            pm_model.relative_linear.weight.copy_(torch.tensor([[0.8, -0.4], [-0.2, 0.1]]))
        pm_gamma = pm_model(**pm_batch, exposure=torch.ones(2, 1) * 20)[2]["gamma"]
        torch.testing.assert_close(0.8 * pm_gamma[0].square() + 0.2 * pm_gamma[1].square(), torch.ones(8), rtol=0, atol=1e-6)
        self.assertFalse(torch.allclose(mu.sum(1), batch["replica_profiles"].mean(1).sum(1)))
        self.assertTrue(all("shared_technical" not in name for name, _ in model.named_parameters()))

    def test_checkpoint_version_guard_rejects_historical_formulation(self):
        from Models.RiboUnmixLightningModule import RiboUnmixLightningModule
        cfg, model, _ = model_fixture(amplitude_mode="predicted")
        module = RiboUnmixLightningModule(model, cfg, adapter=None)
        with self.assertRaisesRegex(ValueError, "Checkpoint formulation differs"):
            module.on_load_checkpoint({"hyper_parameters": {"model_version": "RiboUnmix"}})
        module.on_load_checkpoint({"hyper_parameters": {"formulation": model.FORMULATION}})

    def test_metrics_distinguish_spearman_amplitude_and_zero_cases(self):
        metrics = profile_metrics(np.array([1., 2., 3., 40.]), np.array([1., 2., 3., 4.]))
        self.assertAlmostEqual(metrics["spearman"], 1)
        self.assertLess(metrics["pcc"], 0.9)
        zero = profile_metrics(np.zeros(4), np.arange(1, 5))
        self.assertTrue(np.isnan(zero["pcc"]))
        self.assertEqual(zero["prediction_zero"], 1)
        np.testing.assert_array_equal(mean_one(np.zeros(4)), np.zeros(4))
        single = profile_metrics(np.array([2.]), np.array([1.]))
        self.assertTrue(np.isnan(single["pcc"]))
        self.assertTrue(np.isnan(single["top10_site_recall"]))
        self.assertEqual(single["rmse"], 0)


if __name__ == "__main__":
    unittest.main()
