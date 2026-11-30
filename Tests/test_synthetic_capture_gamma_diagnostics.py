"""Small independent checks for the saved-export gamma diagnostics."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import nbinom

from analyses.explain_synthetic_capture_gamma import (
    expected_nb2_excess_nll, normalize_expected, reference_profiles,
    select_example, shared_metrics,
)


class CaptureGammaDiagnosticTests(unittest.TestCase):
    def test_nb2_kl_matches_direct_probability_sum(self):
        truth, prediction, alpha = np.array([.7, 2.]), np.array([1.2, .9]), .1
        r = 1 / alpha
        y = np.arange(400)
        exact = []
        for a, b in zip(truth, prediction):
            lp = nbinom.logpmf(y, r, r / (r + a))
            lq = nbinom.logpmf(y, r, r / (r + b))
            exact.append(np.sum(np.exp(lp) * (lp - lq)))
        self.assertAlmostEqual(expected_nb2_excess_nll(truth, prediction, alpha), float(np.mean(exact)), places=12)
        self.assertEqual(expected_nb2_excess_nll(truth, truth, alpha), 0.)

    def test_centered_oracle_corrects_shape_and_removal_loses_it(self):
        expected = np.array([[.25, .75, 1.5, 1.5], [1.5, 1.5, .75, .25]])
        H, log_gamma = reference_profiles(expected)
        np.testing.assert_allclose(log_gamma.mean(0), 0, atol=1e-14)
        np.testing.assert_allclose(log_gamma.mean(1), 0, atol=1e-14)
        np.testing.assert_allclose(normalize_expected(H * np.exp(log_gamma)), expected, atol=1e-14)
        self.assertGreater(np.mean((normalize_expected(H) - expected) ** 2), .1)

    def test_normalization_removes_scale_not_shape(self):
        L, gamma = np.array([.5, 1., 1.5]), np.array([.5, 1., 2.])
        s = normalize_expected(L * gamma)
        np.testing.assert_allclose(s, normalize_expected(L * (7 * gamma)))
        self.assertFalse(np.allclose(s, L))
        # Finite-difference derivative of log shape wrt one log correction.
        eps, j = 1e-6, 1
        shifted = gamma.copy(); shifted[j] *= np.exp(eps)
        derivative = (np.log(normalize_expected(L * shifted)) - np.log(s)) / eps
        np.testing.assert_allclose(derivative, np.eye(3)[:, j] - s[j] / 3, atol=2e-7)

    def test_identical_shared_targets_do_not_require_neutral_corrections(self):
        # An exact counterexample to using L similarity as a test of gamma's
        # usefulness: the arithmetic and geometric references both equal K,
        # although neither library can be reconstructed with gamma=1.
        K = np.array([.5, 1.5, .5, 1.5])
        u = np.array([.8, .8, -.8, -.8])
        gamma = np.exp(np.stack([u, -u]))
        expected = normalize_expected(K * gamma)
        H, _ = reference_profiles(expected)
        np.testing.assert_allclose(H, K, atol=1e-14)
        np.testing.assert_allclose(expected.mean(0), K, atol=1e-14)
        self.assertGreater(np.mean((expected - K) ** 2), .1)

    def test_constant_pcc_is_undefined_and_no_rescaling_of_L(self):
        L, U = np.ones(3), np.array([.5, 1., 1.5])
        result = shared_metrics(L, U, U, U, np.array([U, U]))
        self.assertTrue(np.isnan(result['L_pair_pcc']))
        self.assertAlmostEqual(result['L_pair_rmse'], np.sqrt(1 / 6))

    def test_example_selection_depends_only_on_length_and_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'oracle.parquet'
            pq.write_table(pa.Table.from_pylist([
                {'transcript_id': 'b', 'codon_ids': [1] * 201},
                {'transcript_id': 'a', 'codon_ids': [1] * 199},
                {'transcript_id': 'c', 'codon_ids': [1] * 150},
            ]), path)
            self.assertEqual(select_example(path), ('a', 199))


if __name__ == '__main__':
    unittest.main()
