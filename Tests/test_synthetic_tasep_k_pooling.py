"""Independent checks for kinetic-target pooling, zeros and paired uncertainty."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr

from analyses.analyze_synthetic_tasep_k_pooling import (
    bootstrap_difference, count_rows, estimators, geometric_mean, scores, tolerant_ranks,
)


class KPoolingTests(unittest.TestCase):
    def test_hand_computed_means_and_zero_handling(self):
        x = np.array([[1., 0, 9], [4., 4, 1]])
        np.testing.assert_allclose(geometric_mean(x), [2, 0, 3])
        np.testing.assert_allclose(geometric_mean(x, .5), np.sqrt((x[0]+.5)*(x[1]+.5)))
        for bad in [np.array([1., 2]), np.array([[-1.]]), np.array([[np.nan]])]:
            with self.assertRaises(ValueError):
                geometric_mean(bad)

    def test_common_capture_factor_and_replica_hierarchy(self):
        q = np.array([[.5, 1, 1.5], [1.5, 1, .5]])
        c = np.array([[.1, .4, .9], [.9, .4, .1]])
        names, values = estimators(c[:, None, :] * q[None, :, :], observed=False)
        got = dict(zip(names, values))
        np.testing.assert_allclose(got['arithmetic'], q.mean(axis=0) * c.mean(axis=0))
        np.testing.assert_allclose(got['geometric_strict'], q.mean(axis=0) * np.sqrt(c[0]*c[1]))
        np.testing.assert_allclose(got['geometric_replicas_strict'], np.sqrt(q[0]*q[1]*c[0]*c[1]))
        self.assertFalse(np.allclose(got['geometric_strict'], got['geometric_replicas_strict']))

    def test_geometric_scaling_cancels_after_shape_normalization(self):
        x = np.array([[1., 2, 9], [4., 8, 1]])
        a = geometric_mean(x)
        b = geometric_mean(x / x.mean(axis=1, keepdims=True))
        np.testing.assert_allclose(a/a.mean(), b/b.mean())

    def test_multiplicative_counterexample_geometry_can_be_better(self):
        # All capture probabilities are <=1. Their product is spatially
        # constant, whereas their arithmetic mean is not: no universal winner.
        truth = np.array([.5, 1., 1.5])
        capture = np.array([[.1, .2, .4], [.8, .4, .2]])
        profiles = capture * truth
        result = scores(np.stack([profiles.mean(axis=0), geometric_mean(profiles)]),
                        {'k': truth, 'q': truth})
        self.assertGreater(result['k_rmse'][0], .01)
        self.assertLess(result['k_rmse'][1], 1e-14)

    def test_adding_views_can_destroy_strict_geometric_support(self):
        x = np.array([[0., 2., 3.], [1., 0., 3.], [1., 2., 0.]])
        self.assertGreater(geometric_mean(x[:2]).sum(), 0)
        np.testing.assert_array_equal(geometric_mean(x), 0)
        self.assertGreater(x.mean(axis=0).min(), 0)

    def test_scores_against_scipy_and_exact_rmse(self):
        truth = np.array([1., 2, 2, 4, 6])
        rows = np.array([[0., 1, 1, 3, 4], [4., 3, 3, 1, 0]])
        result = scores(rows, {'k': truth, 'q': truth})
        for i, row in enumerate(rows):
            self.assertAlmostEqual(result['k_pcc'][i], pearsonr(row, truth).statistic, places=14)
            self.assertAlmostEqual(result['k_spearman'][i], spearmanr(row, truth).statistic, places=14)
            self.assertAlmostEqual(result['k_rmse'][i], np.sqrt(np.mean((row/row.mean()-truth/truth.mean())**2)), places=14)

    def test_failed_geometry_is_not_deleted_from_rmse(self):
        truth = np.array([.5, 1., 1.5])
        result = scores(np.array([[0., 0, 0], [1., 1, 1], [np.nan]*3]), {'k': truth, 'q': truth})
        np.testing.assert_allclose(result['k_rmse'], np.sqrt(1/6))
        np.testing.assert_array_equal(result['shape_defined'], [0, 1, 0])
        self.assertTrue(np.isnan(result['k_pcc']).all())
        self.assertTrue(np.isnan(result['k_log_rmse'][[0, 2]]).all())

    def test_floating_point_constants_have_undefined_correlation(self):
        for length in (12, 180, 301, 1000):
            truth = np.arange(1., length+1)
            result = scores(np.full((1, length), 4.1), {'k': truth, 'q': truth})
            self.assertTrue(np.isnan(result['k_pcc'][0]))

    def test_numerical_roundoff_does_not_create_significant_differences(self):
        result = bootstrap_difference(np.ones(20), np.ones(20)+1e-15, seed=3, draws=100)
        self.assertEqual(result['mean_difference'], 0)
        self.assertEqual(result['ci_low'], 0)
        self.assertEqual(result['ci_high'], 0)
        self.assertEqual(result['fraction_tied'], 1)

    def test_rank_ties_are_robust_to_geometric_roundoff(self):
        x = np.array([[3., 1., 2., 2.+1e-15, 1.+1e-15]])
        np.testing.assert_array_equal(tolerant_ranks(x), [[5., 1.5, 3.5, 3.5, 1.5]])
        np.testing.assert_array_equal(tolerant_ranks(x[:, ::-1]), [[1.5, 3.5, 3.5, 1.5, 5.]])

    def test_equivalent_log_formulas_have_identical_spearman(self):
        rng = np.random.default_rng(13)
        libraries = rng.poisson(.3, size=(4, 2, 2000)).mean(axis=1)
        direct = geometric_mean(libraries, .5)
        alternative = .5*np.exp(np.log1p(2*libraries).mean(axis=0))
        truth = rng.uniform(.1, 2., size=2000)
        result = scores(np.stack([direct, alternative]), {'k': truth, 'q': truth})
        self.assertEqual(result['k_spearman'][0], result['k_spearman'][1])
        np.testing.assert_allclose(result['k_pcc'][0], result['k_pcc'][1], atol=1e-14)

    def test_short_domain_undefined_and_perfect_shapes(self):
        one = scores(np.array([[1.]]), {'k': np.ones(1), 'q': np.ones(1)})
        self.assertTrue(np.isnan(one['k_rmse'][0]))
        truth = np.array([.5, 1., 1.5])
        perfect = scores(np.array([truth, 9*truth]), {'k': truth, 'q': truth})
        np.testing.assert_allclose(perfect['k_rmse'], 0, atol=1e-15)
        np.testing.assert_allclose(perfect['k_pcc'], 1, atol=1e-15)
        np.testing.assert_allclose(perfect['k_log_rmse'], 0, atol=1e-15)

    def test_identical_regularization_and_subtraction_effect(self):
        x = np.array([[[0., 2, 5], [0., 4, 7]], [[2., 0, 1], [4., 0, 3]]])
        names, rows = estimators(x, observed=True)
        got = dict(zip(names, rows))
        np.testing.assert_allclose(got['arithmetic_pc0.5'], x.mean(axis=(0,1))+.5)
        np.testing.assert_allclose(got['geometric_pc0.5']-.5, got['geometric_subtract_pc0.5'])
        truth = np.array([.5, 1, 1.5])
        result = scores(np.stack([got['geometric_pc0.5'], got['geometric_subtract_pc0.5']]), {'k': truth, 'q': truth})
        self.assertAlmostEqual(result['k_pcc'][0], result['k_pcc'][1], places=14)
        self.assertNotAlmostEqual(result['k_rmse'][0], result['k_rmse'][1])

    def test_pair_bootstrap_sign_and_determinism(self):
        a = np.arange(10.)
        result = bootstrap_difference(a, a-2., seed=9, draws=100)
        self.assertEqual(result['n_pairs'], 10)
        self.assertEqual(result['mean_difference'], 2)
        self.assertEqual(result['ci_low'], 2)
        self.assertEqual(result['ci_high'], 2)
        self.assertEqual(result['fraction_positive'], 1)
        self.assertEqual(result, bootstrap_difference(a, a-2., seed=9, draws=100))

    def test_count_stream_rejects_bad_annotation_and_mean(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'counts.parquet'
            def save(mean, sample='d_rep2'):
                pq.write_table(pa.table({'transcript_id':['t']*3,
                    'sample':['d_rep1',sample,'d_mean'],
                    'rib_profile':[[0.,2.],[2.,4.],mean]}), path)
            save([1.,3.])
            rows = list(count_rows(path))
            np.testing.assert_array_equal(rows[0][1], [[0.,2.],[2.,4.]])
            save([1.,2.])
            with self.assertRaises(ValueError):
                list(count_rows(path))
            save([1.,3.], sample='d_mean')
            with self.assertRaises(ValueError):
                list(count_rows(path))


if __name__ == '__main__':
    unittest.main()
