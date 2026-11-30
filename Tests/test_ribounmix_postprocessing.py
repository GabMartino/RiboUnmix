"""Unit tests for purely observable post-hoc gauge re-weighting and NB2-MAP count fusion."""
from __future__ import annotations

import unittest

import numpy as np

from Utils.ribounmix_postprocessing import (
    canonical_two_readouts,
    compute_observable_inverse_variance_weights,
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)


class ObservablePostprocessingTests(unittest.TestCase):
    def test_inverse_variance_weights_are_invariant_to_training_gauge_and_shared_bias(self) -> None:
        rng = np.random.default_rng(123)
        D = 4
        true_stds = np.array([0.60, 0.30, 0.20, 0.50], dtype=np.float64)
        pi_train_a = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        pi_train_b = np.array([0.65, 0.20, 0.10, 0.05], dtype=np.float64)

        stacks_a, stacks_b = [], []
        L_list_a, L_list_b = [], []
        for _ in range(40):
            L_len = int(rng.integers(120, 260))
            L_raw = mean_one(np.exp(rng.normal(0.0, 0.35, size=L_len)))
            shared_sigma = rng.normal(0.0, 0.45, size=L_len)
            u = rng.normal(0.0, 1.0, size=(D, L_len)) * true_stds[:, None]
            u = u - u.mean(axis=1, keepdims=True)
            g_raw_a = np.exp(u)
            g_raw_b = np.exp(u + shared_sigma[None, :])
            L_a, g_a, _ = reanchor_power_gauge(L_raw, g_raw_a, pi_train_a, tau=2.0, verify=True)
            L_b, g_b, _ = reanchor_power_gauge(
                mean_one(L_raw * np.exp(-shared_sigma)), g_raw_b, pi_train_b, tau=3.5, verify=True
            )
            stacks_a.append(g_a)
            stacks_b.append(g_b)
            L_list_a.append(L_a)
            L_list_b.append(L_b)

        pi_prime_a, v_a = compute_observable_inverse_variance_weights(
            stacks_a, return_variances=True
        )
        pi_prime_b, v_b = compute_observable_inverse_variance_weights(
            stacks_b, return_variances=True
        )

        np.testing.assert_allclose(v_a, v_b, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(pi_prime_a, pi_prime_b, rtol=1e-11, atol=1e-11)
        self.assertAlmostEqual(float(pi_prime_a.sum()), 1.0, places=12)
        self.assertEqual(int(np.argmax(pi_prime_a)), 2)
        self.assertEqual(int(np.argmin(pi_prime_a)), 0)

        # Re-anchoring same underlying shapes under different training gauges gives identical L'_t
        for L_a, g_a in zip(L_list_a[:5], stacks_a[:5]):
            L_alt, g_alt, _ = reanchor_power_gauge(L_a, g_a, pi_train_b, tau=2.0, verify=True)
            Lt_1, gt_1, _ = reanchor_power_gauge(L_a, g_a, pi_prime_a, tau=2.0, verify=True)
            Lt_2, gt_2, _ = reanchor_power_gauge(L_alt, g_alt, pi_prime_a, tau=2.0, verify=True)
            np.testing.assert_allclose(Lt_1, Lt_2, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(gt_1, gt_2, rtol=1e-11, atol=1e-11)

    def test_unity_gamma_returns_exact_uniform_weights(self) -> None:
        stacks = [np.ones((5, 80), dtype=np.float64), np.ones((5, 140), dtype=np.float64)]
        pi_prime, v_hat = compute_observable_inverse_variance_weights(
            stacks, return_variances=True
        )
        np.testing.assert_allclose(v_hat, np.zeros(5), atol=1e-15)
        np.testing.assert_allclose(pi_prime, np.full(5, 0.2), rtol=1e-12, atol=1e-12)

    def test_double_centered_variance_matches_exact_analytical_expectation(self) -> None:
        rng = np.random.default_rng(7)
        D = 4
        true_vars = np.array([0.40, 0.10, 0.20, 0.50], dtype=np.float64)
        # Exact expectation of Var_i(u_d - u_bar): ((D-1)/D)^2 v_d + (1/D^2) sum_{e != d} v_e
        # scaled by (L - 1) / L for sample centering across L codons.
        L = 500
        expected_vars = (
            (((D - 1) / D) ** 2 * true_vars + (1.0 / D**2) * (true_vars.sum() - true_vars))
            * ((L - 1.0) / L)
        )
        expected_pi = (1.0 / expected_vars) / np.sum(1.0 / expected_vars)

        stacks = [
            np.exp(rng.normal(0.0, 1.0, size=(D, L)) * np.sqrt(true_vars)[:, None])
            for _ in range(300)
        ]
        pi_hat, v_hat = compute_observable_inverse_variance_weights(
            stacks, return_variances=True
        )
        np.testing.assert_allclose(v_hat, expected_vars, rtol=0.025)
        np.testing.assert_allclose(pi_hat, expected_pi, rtol=0.025)

    def test_canonical_two_readouts_zero_count_and_deep_count_limits(self) -> None:
        rng = np.random.default_rng(99)
        D, L = 4, 60
        K_true = mean_one(np.exp(rng.normal(0.0, 0.5, size=L)))
        L_prior = mean_one(np.exp(rng.normal(0.0, 0.3, size=L)))
        gamma = np.exp(rng.normal(0.0, 0.25, size=(D, L)))
        pi_prime = compute_observable_inverse_variance_weights([gamma])

        # Zero test counts -> exact Scope A prior L'_t
        zero_out = canonical_two_readouts(
            L_prior, gamma, pi_prime, y_obs=np.zeros((D, L)), verify_gauge=True
        )
        np.testing.assert_allclose(zero_out["scope_b_K_map"], zero_out["scope_a_L_tilde"], atol=1e-12)

        # High noiseless Poisson-limit counts generated from K_true * gamma'_{d} -> recovers K_true
        _, gamma_tilde, _ = reanchor_power_gauge(L_prior, gamma, pi_prime, tau=2.0)
        deep_y = np.stack([500.0 * mean_one(K_true * gamma_tilde[d]) for d in range(D)], axis=0)
        k_map = solve_scope_b_nb2_map(
            zero_out["scope_a_L_tilde"], gamma_tilde, deep_y, alpha=1e-4, lam=2.0, n_steps=6
        )
        pcc = float(np.corrcoef(k_map, K_true)[0, 1])
        self.assertGreater(pcc, 0.999)


if __name__ == "__main__":
    unittest.main()
