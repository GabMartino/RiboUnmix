"""Scientific contracts for v2 scale estimation, gauges and matched ablations."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch
from torch.nn.utils.rnn import pack_padded_sequence
import yaml

from Models.RiboUnmix import RiboUnmix
from Models.RiboUnmix.amplitude import implicit_nb_log_amplitude, profile_nb_amplitude
from Models.RiboUnmixLightningModule import RiboUnmixLightningModule, replica_nb_scores
from Models.utils.stable_numerics import nb2_nll_from_log_mean
from run_ribounmix_experiments import build_plan, load_training_config, task_config, ROOT
from analyses.analyze_ribounmix import paired_comparisons


def configuration(**v2):
    cfg = load_training_config(ROOT / "config/config_ribounmix_tasep.yaml")
    model = cfg["model"]
    model["biological_params"].update(input_size=4, hidden_size=4, num_layers=1)
    model["dataset_bias_params"].update(num_datasets=2, context_gru_hidden_size=4, context_gru_num_layers=1,
        use_nucleotide_amino_acid_embeddings=False, position_features=["rel_pos"])
    # Profiled modes remain diagnostic controls; the production default is
    # now count-independent predicted amplitude.
    model["v2"]["amplitude_mode"] = "profiled_nb"
    model["v2"].update(v2)
    return cfg


def model_fixture(**options):
    cfg = configuration(**options)
    torch.manual_seed(42)
    model = RiboUnmix(cfg["model"], selected_dataset_names=["a", "b"], selected_dataset_ids=[0, 1],
        reference_dataset_names=["a", "b"], reference_dataset_ids=[0, 1], reference_dataset_quality_weights=[1, 1])
    model.eval()
    n = 8
    x = torch.arange(n * 4).reshape(1, n, 4).float() / 20
    bio = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [0., 0.], [1., 1.], [1., 0.], [0., 1.]])
    tech = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [1., 0.], [0., 1.], [1., 1.], [0., 0.]])
    batch = {"x_packed": pack_padded_sequence(x, [n], batch_first=True),
             "codon_ids": torch.arange(n).expand(2, -1), "id_datasets": torch.tensor([0, 1]),
             "mask": torch.ones(2, n, dtype=torch.bool), "profile_mask": torch.ones(2, n, dtype=torch.bool),
             "sample_ids": ["t", "t"], "transcript_group_index": torch.zeros(2, dtype=torch.long),
             "biological_features": bio[None].expand(2, -1, -1), "technical_features": tech[None].expand(2, -1, -1),
             "replica_profiles": torch.tensor([[[0., 2., 20., 1., 4., 5., 0., 1.], [1., 3., 12., 0., 6., 2., 1., 0.]],
                                                [[3., 0., 2., 12., 1., 1., 9., 4.], [1., 0., 4., 7., 3., 2., 11., 0.]]]),
             "replica_mask": torch.ones(2, 2, dtype=torch.bool)}
    return cfg, model, batch


class AmplitudeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.shape = torch.tensor([[.1, 1., 5., .4]], dtype=torch.float64).log()
        self.y = torch.tensor([[[0., 4., 50., 1.], [1., 9., 7., 2.]]], dtype=torch.float64)
        self.mask = torch.ones(1, 4, dtype=torch.bool)
        self.rm = torch.ones(1, 2, dtype=torch.bool)
        self.la = torch.full_like(self.shape, np.log(.1))

    def test_matches_independent_scalar_optimizer_and_does_not_force_total(self):
        fit = profile_nb_amplitude(self.shape, self.y, self.mask, self.rm, self.la)
        def nll(eta):
            return float(nb2_nll_from_log_mean(self.y, self.shape[:, None] + eta, self.la[:, None]).sum())
        oracle = minimize_scalar(nll, bounds=(-10, 10), method="bounded", options={"xatol": 1e-11})
        self.assertAlmostEqual(float(fit["log_amplitude"]), oracle.x, places=6)
        self.assertLess(abs(float(fit["score"])), 1e-7)
        predicted_total = (fit["log_amplitude"] + self.shape).exp().sum() * 2
        self.assertFalse(bool(torch.isclose(predicted_total, self.y.sum(), rtol=1e-6, atol=1e-6)))

    def test_envelope_gradient_matches_finite_difference(self):
        shape = self.shape.clone().requires_grad_()
        fit = profile_nb_amplitude(shape, self.y, self.mask, self.rm, self.la)
        value = nb2_nll_from_log_mean(self.y, shape[:, None] + fit["log_amplitude"][:, :, None], self.la[:, None]).sum()
        value.backward()
        step = 1e-5
        numerical = []
        for j in range(4):
            values = []
            for sign in (-1, 1):
                perturbed = self.shape.clone(); perturbed[0, j] += sign * step
                eta = profile_nb_amplitude(perturbed, self.y, self.mask, self.rm, self.la)["log_amplitude"]
                values.append(float(nb2_nll_from_log_mean(self.y, perturbed[:, None] + eta[:, :, None], self.la[:, None]).sum()))
            numerical.append((values[1] - values[0]) / (2 * step))
        np.testing.assert_allclose(shape.grad[0], numerical, atol=2e-6)

    def test_padding_and_absent_replica_do_not_change_estimate(self):
        padded = torch.cat((self.shape, torch.tensor([[100.]], dtype=torch.float64)), 1)
        y = torch.cat((self.y, torch.ones(1, 2, 1, dtype=torch.float64) * 9999), 2)
        y = torch.cat((y, torch.full_like(y[:, :1], 99999)), 1)
        reference = profile_nb_amplitude(self.shape, self.y, self.mask, self.rm, self.la)
        fit = profile_nb_amplitude(padded, y, torch.tensor([[True] * 4 + [False]]), torch.tensor([[True, True, False]]),
                                   torch.full_like(padded, np.log(.1)))
        torch.testing.assert_close(fit["log_amplitude"], reference["log_amplitude"])

    def test_all_zero_boundary_is_explicit(self):
        fit = profile_nb_amplitude(self.shape, torch.zeros_like(self.y), self.mask, self.rm, self.la)
        self.assertTrue(bool(fit["at_lower_bound"]))
        self.assertAlmostEqual(float(fit["log_amplitude"].exp()), 1e-8, places=14)

    def test_dispersion_envelope_gradient_matches_finite_difference(self):
        dispersion = self.la.clone().requires_grad_()
        fit = profile_nb_amplitude(self.shape, self.y, self.mask, self.rm, dispersion)
        value = nb2_nll_from_log_mean(self.y, self.shape[:, None] + fit["log_amplitude"][:, :, None],
                                     dispersion[:, None]).sum()
        value.backward()
        step = 1e-5
        numerical = []
        for j in range(4):
            values = []
            for sign in (-1, 1):
                perturbed = self.la.clone(); perturbed[0, j] += sign * step
                eta = profile_nb_amplitude(self.shape, self.y, self.mask, self.rm, perturbed)["log_amplitude"]
                values.append(float(nb2_nll_from_log_mean(self.y, self.shape[:, None] + eta[:, :, None],
                                                          perturbed[:, None]).sum()))
            numerical.append((values[1] - values[0]) / (2 * step))
        np.testing.assert_allclose(dispersion.grad[0], numerical, atol=2e-6)

    def test_downstream_non_scale_invariant_gradient_includes_fitted_amplitude(self):
        shape = self.shape.clone().requires_grad_()
        fit = profile_nb_amplitude(shape, self.y, self.mask, self.rm, self.la)
        eta = implicit_nb_log_amplitude(fit, shape, self.y, self.mask, self.rm, self.la)
        torch.testing.assert_close(eta, fit["log_amplitude"], rtol=0, atol=0)
        # A simple non-scale-invariant statistic independently exercises the
        # implicit derivative needed by transformed PCC.
        value = torch.log1p((shape + eta).exp()).square().sum()
        value.backward()
        step = 1e-5
        numerical = []
        for j in range(4):
            values = []
            for sign in (-1, 1):
                perturbed = self.shape.clone(); perturbed[0, j] += sign * step
                fitted = profile_nb_amplitude(perturbed, self.y, self.mask, self.rm, self.la)["log_amplitude"]
                values.append(float(torch.log1p((perturbed + fitted).exp()).square().sum()))
            numerical.append((values[1] - values[0]) / (2 * step))
        np.testing.assert_allclose(shape.grad[0], numerical, atol=2e-6)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_predicted_amplitude_and_profiles_ignore_counts(self):
        _, model, batch = model_fixture(amplitude_mode="predicted")
        a = model(**batch, exposure=torch.ones(2, 1) * 20)
        altered = dict(batch, replica_profiles=batch["replica_profiles"] * 100)
        b = model(**altered, target=torch.ones(2, 8) * 999, exposure=torch.ones(2, 1) * 20)
        for key in ("L_bio", "gamma", "amplitude", "log_mu"):
            torch.testing.assert_close(a[2][key], b[2][key])

    def test_unity_is_exact_and_shared_head_is_absent(self):
        _, model, batch = model_fixture(correction_mode="unity")
        self.assertFalse(hasattr(model, "shared_technical_linear"))
        extra = model(**batch)[2]
        self.assertTrue(torch.equal(extra["gamma"], torch.ones_like(extra["gamma"])))
        self.assertNotIn("log_gamma_shared", extra)

    def test_known_capture_is_physical_not_centered(self):
        _, model, batch = model_fixture(correction_mode="known_capture")
        c = torch.linspace(.1, .8, 8).expand(2, -1)
        extra = model(**batch, known_capture=c)[2]
        torch.testing.assert_close(extra["gamma"], c)
        self.assertGreater(abs(float(extra["log_gamma"].mean())), .2)

    def test_restricted_relative_gauges_on_trimmed_support(self):
        _, model, batch = model_fixture(biological_architecture="linear_features", relative_architecture="linear_features")
        batch["profile_mask"][:, 0] = False; batch["profile_mask"][:, -1] = False
        with torch.no_grad():
            model.biological_linear.weight.copy_(torch.tensor([[.6, -.35]]))
            model.relative_linear.weight.copy_(torch.tensor([[.5, -.2], [-.5, .2]]))
        extra = model(**batch)[2]
        domain = batch["profile_mask"]
        self.assertEqual(extra["reference_gauge"], "arithmetic")
        torch.testing.assert_close(extra["L_bio"][domain].reshape(2, 6).mean(1), torch.ones(2))
        torch.testing.assert_close(extra["log_gamma_centered_logit"][domain].reshape(2, 6).mean(1), torch.zeros(2), atol=1e-6, rtol=0)
        torch.testing.assert_close(extra["log_gamma_centered_logit"].mean(0), torch.zeros(8), atol=1e-6, rtol=0)
        # Pointwise arithmetic conservation sum_d pi_d * gamma_{d,t,i} = 1
        torch.testing.assert_close(extra["gamma"].mean(0), torch.ones(8), atol=1e-6, rtol=0)
        # Native L_bio is identically the arithmetic consensus of the composite shapes L_bio * gamma
        composite_shape = extra["L_bio"] * extra["gamma"]
        torch.testing.assert_close(composite_shape.mean(0), extra["L_bio"][0], atol=1e-6, rtol=0)

    def test_gru_arithmetic_gauge_matches_chunked_training_path_and_conserves_flux(self):
        _, model, batch = model_fixture(reference_gauge="arithmetic")
        batch["profile_mask"][:, 0] = False; batch["profile_mask"][:, -1] = False
        domain = batch["profile_mask"]
        model.eval()
        extra_eval = model(**batch)[2]
        model.train()
        model.gamma_reference_chunk_size = 1
        extra_train = model(**batch)[2]
        torch.testing.assert_close(extra_eval["log_gamma"], extra_train["log_gamma"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(extra_eval["gamma"].mean(0), torch.ones(8), atol=1e-6, rtol=0)
        torch.testing.assert_close(extra_eval["log_gamma_centered_logit"][domain].reshape(2, 6).mean(1), torch.zeros(2), atol=1e-6, rtol=0)
        torch.testing.assert_close((extra_eval["L_bio"] * extra_eval["gamma"]).mean(0), extra_eval["L_bio"][0], atol=1e-6, rtol=0)

    def test_legacy_geometric_reference_gauge_remains_available(self):
        _, model, batch = model_fixture(
            biological_architecture="linear_features",
            relative_architecture="linear_features",
            reference_gauge="geometric",
        )
        batch["profile_mask"][:, 0] = False; batch["profile_mask"][:, -1] = False
        with torch.no_grad():
            model.biological_linear.weight.copy_(torch.tensor([[.6, -.35]]))
            model.relative_linear.weight.copy_(torch.tensor([[.5, -.2], [-.5, .2]]))
        extra = model(**batch)[2]
        domain = batch["profile_mask"]
        self.assertEqual(extra["reference_gauge"], "geometric")
        torch.testing.assert_close(extra["L_bio"][domain].reshape(2, 6).mean(1), torch.ones(2))
        torch.testing.assert_close(extra["log_gamma_relative"][domain].reshape(2, 6).mean(1), torch.zeros(2), atol=1e-7, rtol=0)
        torch.testing.assert_close(extra["log_gamma_relative"].mean(0), torch.zeros(8), atol=1e-7, rtol=0)

    def test_library_dependent_support_is_rejected(self):
        _, model, batch = model_fixture()
        batch["profile_mask"][0, 0] = False
        with self.assertRaisesRegex(ValueError, "same profile_mask"):
            model(**batch)

    def test_known_capture_oracle_can_reconstruct_planted_means(self):
        _, model, batch = model_fixture(
            amplitude_mode="supplied",
            correction_mode="known_capture",
            biological_architecture="linear_features",
            shape_orthogonalization=False,
        )
        with torch.no_grad():
            model.biological_linear.weight.copy_(torch.tensor([[.6, -.35]]))
        raw = (batch["biological_features"] @ torch.tensor([.6, -.35])).exp()
        K = raw / raw.mean(1, keepdim=True)
        c = torch.linspace(.1, .8, 8).expand(2, -1)
        A = torch.tensor([[10.], [30.]])
        output = model(**batch, known_capture=c, supplied_amplitude=A)
        torch.testing.assert_close(output[0], A * K * c)
        # With canonical shape_orthogonalization=True, shape is normalized to mean one.
        _, norm_model, norm_batch = model_fixture(
            amplitude_mode="supplied",
            correction_mode="known_capture",
            biological_architecture="linear_features",
            shape_orthogonalization=True,
        )
        with torch.no_grad():
            norm_model.biological_linear.weight.copy_(torch.tensor([[.6, -.35]]))
        norm_output = norm_model(**norm_batch, known_capture=c, supplied_amplitude=A)
        expected_shape = (K * c) / (K * c).mean(1, keepdim=True)
        torch.testing.assert_close(norm_output[0], A * expected_shape)

    def test_cross_replica_calibration_does_not_use_scored_counts(self):
        cfg, model, batch = model_fixture()
        module = RiboUnmixLightningModule(model, cfg, adapter=None)
        a = module.cross_replica(batch, model(**batch))[1]
        changed = dict(batch, replica_profiles=batch["replica_profiles"].clone())
        changed["replica_profiles"][:, 1] *= 5
        b = module.cross_replica(changed, model(**changed))[1]
        torch.testing.assert_close(a[:, 0], b[:, 0])
        self.assertFalse(torch.allclose(a[:, 1], b[:, 1]))

    def test_normalized_reference_uses_individual_replica_scales_in_nll(self):
        cfg, model, batch = model_fixture(amplitude_mode="observed_mean_normalized")
        module = RiboUnmixLightningModule(model, cfg, adapter=None)
        batch["sample_weights"] = torch.ones(2)
        output = model(**{k: v for k, v in batch.items() if k != "sample_weights"})
        _, actual = module.objective(batch, output)
        S = batch["replica_profiles"].mean(2)
        lm = S.log()[:, :, None] + output[2]["log_shape"][:, None]
        expected = replica_nb_scores(batch["replica_profiles"], lm, output[1], batch["profile_mask"], batch["replica_mask"])
        torch.testing.assert_close(actual, expected)

    def test_length_tempering_scales_only_the_nb_term(self):
        cfg, model, batch = model_fixture(amplitude_mode="observed_mean_normalized")
        cfg["loss"].update(consensus_raw_pcc_weight=0.0, consensus_nb_vst_pcc_weight=0.0)
        module = RiboUnmixLightningModule(model, cfg, adapter=None)
        batch["sample_weights"] = torch.ones(2)
        output = model(**{k: v for k, v in batch.items() if k != "sample_weights"})
        tempered, pair = module.objective(batch, output)
        module.config["loss"]["nb_sequence_reduction"] = "mean"
        plain, same_pair = module.objective(batch, output)
        # 8 codons: (8/1000)^(1-0.75) = 0.30, clamped to the minimum 0.5.
        torch.testing.assert_close(tempered, 0.5 * plain)
        torch.testing.assert_close(pair, same_pair)

    def test_setup_does_not_mutate_config(self):
        cfg = configuration()
        before = copy.deepcopy(cfg["model"])
        RiboUnmix(cfg["model"], selected_dataset_names=["a", "b"], selected_dataset_ids=[0, 1],
            reference_dataset_names=["a", "b"], reference_dataset_ids=[0, 1], reference_dataset_quality_weights=[1, 1])
        self.assertEqual(cfg["model"], before)

    def test_retired_shared_configs_are_not_silently_reinterpreted(self):
        with self.assertRaisesRegex(ValueError, "retired"):
            model_fixture(shared_technical=True)

    def test_saved_v2_checkpoint_loads_strictly_into_canonical_ribounmix(self):
        ckpt_root = ROOT / "results/ribounmix_realistic_tasep_reformulations_123_nb_only_b32_seed42/runs"
        if not ckpt_root.exists():
            self.skipTest("No saved v2 checkpoints found locally")
        run_dirs = sorted(p for p in ckpt_root.iterdir() if (p / "config.yaml").is_file() and list((p / "checkpoints").glob("best-*.ckpt")))
        if not run_dirs:
            self.skipTest("No completed run directory with best-*.ckpt found locally")
        run_dir = run_dirs[0]
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        ckpt_path = sorted((run_dir / "checkpoints").glob("best-*.ckpt"))[0]
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        def _resolve_encoding(raw_path: str) -> Path:
            candidate = Path(raw_path)
            if candidate.is_file():
                return candidate
            campaign_local = run_dir.parents[1] / candidate.name
            if campaign_local.is_file():
                return campaign_local
            return ROOT / "Datasets/encodings" / candidate.name

        enc = {k: yaml.safe_load(_resolve_encoding(v).read_text()) for k, v in cfg["paths"]["encodings"].items() if k != "datasets"}
        ds_path = _resolve_encoding(cfg["paths"]["encodings"]["datasets"])
        if ds_path.is_file():
            ds_enc = yaml.safe_load(ds_path.read_text())
        else:
            ds_enc = json.loads((run_dir.parents[1] / "experiment_manifest.json").read_text())["encoding"]
        names = list(cfg["experiment"]["dataset"])
        ids = [int(ds_enc[n]) for n in names]
        ref_cfg = cfg["model"]["gamma_centering"]["reference"]
        explicit = ref_cfg.get("explicit_weights") or {}
        weights = [float(explicit.get(n, 1.0)) for n in names]
        model = RiboUnmix(
            model_configs=cfg["model"],
            selected_dataset_names=names,
            selected_dataset_ids=ids,
            reference_dataset_names=names,
            reference_dataset_ids=ids,
            reference_dataset_quality_weights=weights,
            nt_encoding=enc["nt"],
            codon_encoding=enc["codon"],
            codon_to_aa_encoding=enc["codon_to_aa"],
            aa_encoding=enc["aa"],
        )
        module = RiboUnmixLightningModule(model, cfg, adapter=None)
        module.on_load_checkpoint(payload)
        missing, unexpected = module.load_state_dict(payload["state_dict"], strict=True)
        self.assertEqual(missing, [])
        self.assertEqual(unexpected, [])


class PlanTests(unittest.TestCase):
    def test_all_stages_are_separate_from_v1_and_matched_pair_settings(self):
        design = yaml.safe_load((ROOT / "config/experiment_designs/ribounmix_experiments.yaml").read_text())
        tasks, encoding, _ = build_plan(design, Path("/tmp/v2-scientific-plan"), "all", [20])
        self.assertEqual(set(t["stage"] for t in tasks), set(design["stages"]))
        self.assertEqual(len(tasks), len({t["task_id"] for t in tasks}))
        pair = [t for t in tasks if t["stage"] == "balanced"]
        base = load_training_config(ROOT / "config/config_ribounmix_tasep.yaml")
        a, b = [task_config(base, design, Path("/tmp/v2-scientific-plan"), t, encoding) for t in pair]
        for cfg in (a, b):
            cfg.pop("name"); cfg["paths"].pop("checkpoints"); cfg["paths"].pop("logs"); cfg["paths"].pop("results")
            cfg["model"].pop("mean_correction"); cfg["model"]["v2"].pop("correction_mode")
        self.assertEqual(a, b)

    def test_loss_contrasts_use_the_correct_preexisting_nb_only_baselines(self):
        design = yaml.safe_load((ROOT / "config/experiment_designs/ribounmix_experiments.yaml").read_text())
        rows = []
        for panel, baseline in design["stages"]["loss"]["nb_only_baselines"].items():
            for arm, value in ((baseline, .5), ("raw_pcc", .6)):
                rows.append({"panel": panel, "depth": 20, "arm": arm, "transcript_id": "t", "gene_id": "g",
                             "pcc_L_K": value, "rmse_L_K": 1-value, "nb_crossreplica": 2-value,
                             "rmse_log_gamma_relative": 1-value, "rmse_log_gamma_shared": 1-value})
        table = paired_comparisons(pd.DataFrame(rows), design)
        actual = set(table["comparison"])
        self.assertEqual(actual, {"raw_pcc - relative_gamma", "raw_pcc - shared_gamma"})
        np.testing.assert_allclose(table[table.metric == "pcc_L_K"]["median_paired_difference"], .1)


if __name__ == "__main__":
    unittest.main()
