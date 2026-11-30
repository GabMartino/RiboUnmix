"""Hand-computable cases and independent metric/matching checks; no training."""
from __future__ import annotations

import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr

from analyses.analyze_synthetic_tasep_capture_pooling import (
    Pool, make_pools, peak_matches, pool_profiles, pooling_matrix,
    profile_metrics, triplet_rows,
)


class TasepCapturePoolingTests(unittest.TestCase):
    def test_scores_agree_with_scipy_including_ties(self):
        truth = np.array([.1, 1, 1, 3, 2, 5, .5])
        predictions = np.array([[0, 2, 1, 4, 4, 8, 1], [4, 4, 0, 2, 2, 1, 3.]])
        metrics = profile_metrics(predictions, truth)
        for j, prediction in enumerate(predictions):
            self.assertAlmostEqual(metrics["pcc"][j], pearsonr(prediction, truth).statistic, places=14)
            self.assertAlmostEqual(metrics["spearman"][j], spearmanr(prediction, truth).statistic, places=14)

    def test_scale_invariance_and_perfect_recovery(self):
        truth = np.array([.3, 1., .4, 2., .4, .9, 3., .5, 1.])
        result = profile_metrics(np.array([truth, 17 * truth]), truth)
        for key in ["pcc", "spearman", "top10_recall", "top10_precision", "top10_f1", "top10_jaccard",
                    "top5_recall", "local_peak_recall", "local_peak_precision", "local_peak_f1"]:
            np.testing.assert_allclose(result[key], 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(result["rmse"], 0, atol=1e-14, rtol=0)

    def test_all_zero_counts_are_not_discarded_or_arbitrarily_ranked(self):
        result = profile_metrics(np.zeros((1, 7)), np.array([1, 3, 1, 5, 1, 4, 1.]))
        for key in ["pcc", "spearman", "rmse", "top10_precision", "local_peak_precision"]:
            self.assertTrue(np.isnan(result[key][0]), key)
        self.assertEqual(result["top10_recall"][0], 0)
        self.assertEqual(result["top10_f1"][0], 0)
        self.assertEqual(result["local_peak_recall"][0], 0)

    def test_constant_truth_and_tiny_domain_remain_undefined(self):
        result = profile_metrics(np.array([[1, 2, 3.]]), np.ones(3))
        for key in ["pcc", "spearman", "top10_recall"]:
            self.assertTrue(np.isnan(result[key][0]))
        result = profile_metrics(np.ones((2, 1)), np.ones(1))
        self.assertTrue(all(np.isnan(values).all() for values in result.values()))

    def test_strict_quantile_peak_ties_do_not_create_fake_peaks(self):
        result = profile_metrics(np.array([[1.] * 8 + [2, 2]]), np.arange(1., 11.))
        self.assertEqual(result["n_true_top10"][0], 1)
        self.assertEqual(result["n_predicted_top10"][0], 0)
        self.assertEqual(result["top10_recall"][0], 0)

    def test_unbalanced_capture_remains_after_replica_average(self):
        q = np.array([[.5, 1, 1.5, 1], [1.5, .5, 1, 1.]])
        capture = np.array([[1, .5, .25, .5], [.5, .25, 1, .5]])
        means = (q[0][None, :] * capture + q[1][None, :] * capture) / 2
        np.testing.assert_allclose(means.mean(axis=0), q.mean(axis=0) * capture.mean(axis=0))
        error = profile_metrics(means.mean(axis=0)[None, :], q.mean(axis=0))["rmse"][0]
        self.assertGreater(error, 0)

    def test_uniform_capture_loses_yield_but_not_shape(self):
        truth = np.array([.5, 1, 2, .5])
        result = profile_metrics((.25 * truth)[None, :], truth)
        self.assertAlmostEqual(result["rmse"][0], 0)
        self.assertAlmostEqual(result["pcc"][0], 1)

    def test_raw_and_shape_balanced_pooling_are_distinct(self):
        profiles = np.array([[10., 20, 10], [1, 1, 4.]])
        pools = [Pool("pair", "pair", "pair", (0, 1))]
        values, labels = pool_profiles(profiles, pools, pooling_matrix(pools, 2))
        np.testing.assert_array_equal(values[0], profiles.mean(axis=0))
        np.testing.assert_allclose(values[1], (profiles / profiles.mean(axis=1, keepdims=True)).mean(axis=0))
        self.assertFalse(np.allclose(values[0] / values[0].mean(), values[1]))
        self.assertEqual(labels[1][1], "equal_shape_arithmetic")

    def test_zero_constituent_does_not_silently_change_equal_shape_weights(self):
        pools = [Pool("pair", "pair", "pair", (0, 1))]
        values, _ = pool_profiles(np.array([[0., 0], [2, 4.]]), pools, pooling_matrix(pools, 2))
        np.testing.assert_array_equal(values[0], [1, 2])
        self.assertTrue(np.isnan(values[1]).all())

    def test_pool_hierarchy_and_replica_counts(self):
        design = {"libraries": [{"name": "capture_" + x, "family": x[0]} for x in ["A1", "A2", "B1", "B2"]],
                  "mechanisms": [{"name": f"mechanism{x}"} for x in range(1, 5)]}
        datasets, pools = make_pools(design)
        self.assertEqual(len(datasets), 17)
        self.assertEqual(len(pools), 32)
        np.testing.assert_allclose(pooling_matrix(pools, 17).sum(axis=1), 1)
        self.assertEqual(len(pools[-1].indices), 16)
        self.assertTrue(all(0 not in p.indices for p in pools[1:]))
        self.assertEqual(len([p for p in pools if p.level == "within_family"]), 8)

    def test_one_to_one_peak_matching_exhaustively_against_graph_search(self):
        def independent_maximum(a, b, tolerance):
            if not a:
                return 0
            answer = independent_maximum(a[1:], b, tolerance)
            for j, point in enumerate(b):
                if abs(a[0] - point) <= tolerance:
                    answer = max(answer, 1 + independent_maximum(a[1:], b[:j] + b[j+1:], tolerance))
            return answer
        cases = [c for length in range(4) for c in itertools.combinations(range(6), length)]
        for a, b, tolerance in itertools.product(cases, cases, range(3)):
            self.assertEqual(peak_matches(np.array(a), np.array(b), tolerance),
                             independent_maximum(a, b, tolerance), (a, b, tolerance))

    def test_triplet_validation_and_exact_half_integer_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.parquet"
            def save(mean):
                pq.write_table(pa.table({"transcript_id": ["t"] * 3,
                    "sample": ["gt_rep1", "gt_rep2", "mean"],
                    "rib_profile": [[1., 0, 3], [0., 2, 2], mean]}), path)
            save([.5, 1, 2.5])
            rows = list(triplet_rows(path))
            np.testing.assert_array_equal(rows[0][1], [.5, 1, 2.5])
            save([.5, 1, 2])
            with self.assertRaises(AssertionError):
                list(triplet_rows(path))


if __name__ == "__main__":
    unittest.main()
