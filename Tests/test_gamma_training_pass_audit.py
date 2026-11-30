"""Audit the realized fixed-reference gauge under stochastic training heads.

This is a diagnostic, not a proof of an error in any particular fitted model.
The current training path evaluates requested and reference scores in separate
dropout passes. The exact cross-dataset gauge holds for a single shared set of
realized scores, but need not hold across two independent realizations.
"""
from __future__ import annotations

import unittest

import torch

from Models.RiboUnmix.DatasetBiasSubmodel import DatasetBiasSubmodel
from Tests.test_gamma_centering import _center, _fixed_reference_helper


class GammaTrainingPassAuditTests(unittest.TestCase):
    def test_head_dropout_can_break_realized_training_gauge_but_not_eval_gauge(self) -> None:
        torch.manual_seed(91)
        model = _fixed_reference_helper([0, 1], [1.0, 1.0])
        model.dataset_bias_model = DatasetBiasSubmodel({
            "position_features": ["rel_pos"],
            "codon_embeddings_size": 4,
            "dataset_embeddings_size": 4,
            "num_datasets": 2,
            "num_codons": 64,
            "context_gru_hidden_size": 4,
            "context_gru_num_layers": 1,
            "dataset_multiplicative_allocation_bias_submodule_params": {
                "hidden_size": 4, "dropout": 0.1,
            },
            "dataset_log_sigma_submodule_params": {"hidden_size": 4},
        })
        with torch.no_grad():
            model.dataset_bias_model.observation_bias_head.log_bias_head.weight.fill_(0.2)
        model.eval()
        stable = _center(model, [0, 1])["log_gamma"].detach()
        self.assertLess(float((0.5 * stable.sum(dim=0)).abs().max()), 1e-6)
        model.train()
        deviations = [float((0.5 * _center(model, [0, 1])["log_gamma"].sum(dim=0)).abs().max().detach())
                      for _ in range(12)]
        self.assertGreater(max(deviations), 1e-5)


if __name__ == "__main__":
    unittest.main()
