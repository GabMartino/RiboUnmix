"""Arithmetic grouping, metric equivalence and edge cases for the hierarchy."""
import unittest
import numpy as np

from analyses.analyze_synthetic_tasep_capture_hierarchy import (
    METRICS, hierarchy_metadata, hierarchy_profiles, metrics_for_targets,
)
from analyses.analyze_synthetic_tasep_capture_pooling import profile_metrics


class HierarchyTests(unittest.TestCase):
    def test_hierarchy_exact_and_no_control_leakage(self):
        x = np.arange(17*2*12, dtype=float).reshape(17, 2, 12)
        x[0] = 1e8
        p = hierarchy_profiles(x)
        self.assertEqual(p.shape, (56, 12))
        np.testing.assert_array_equal(p[:34], x.reshape(34, 12))
        np.testing.assert_array_equal(p[34:51], x.mean(axis=1))
        for family in range(4):
            np.testing.assert_array_equal(p[51+family], x[1+4*family:5+4*family].mean(axis=(0, 1)))
        np.testing.assert_array_equal(p[55], x[1:].mean(axis=(0, 1)))

    def test_membership_matches_calculation(self):
        design = dict(mechanisms=[dict(name=f"family{i}") for i in range(4)],
                      libraries=[dict(name=s) for s in ["A1", "A2", "B1", "B2"]])
        groups = hierarchy_metadata(design)
        p = hierarchy_profiles(np.arange(17*2*13, dtype=float).reshape(17, 2, 13))
        for i, group in enumerate(groups):
            if group["children"]:
                np.testing.assert_array_equal(p[i], p[group["children"]].mean(axis=0))
        self.assertEqual(groups[35]["group"], "family0/A1")
        self.assertEqual(groups[50]["group"], "family3/B2")

    def test_metrics_agree_with_existing_independent_path(self):
        x = np.arange(1, 85, dtype=float).reshape(4, 21)
        x[0] = np.array([1, 1, 5, 2, 0, 2, 8]*3)
        x[1] = 0
        x[2] = 2
        targets = np.stack([np.array([1, 2, 9, 1, 2, 3, 4]*3), np.linspace(.5, 2, 21)])
        values = metrics_for_targets(x, targets)
        for k, target in enumerate(targets):
            original = profile_metrics(x, target)
            for j, name in enumerate(METRICS[:-1]):
                np.testing.assert_allclose(values[k, :, j], original[name], atol=2e-15, rtol=2e-15, equal_nan=True)

    def test_positive_rescaling_does_not_change_shape_scores(self):
        x = np.array([[1., 3, 1, 8, 2, 3, 9, 1, 2, 3, 8, 2], [4, 2, 1, 7, 4, 3, 8, 2, 1, 2, 6, 1]])
        t = x + .1
        np.testing.assert_allclose(metrics_for_targets(x, t), metrics_for_targets(x*4, t*2), equal_nan=True)

    def test_identity_and_exact_vs_tolerant_peaks(self):
        t = np.array([[1., 2, 1, 7, 1, 2, 8, 1, 2, 3, 7, 1]])
        result = metrics_for_targets(t, t)[0, 0]
        np.testing.assert_allclose(result[[0, 1, 3, 4, 5, 6, 7, 8, 9]], 1, atol=1e-15)
        self.assertEqual(result[2], 0)
        shifted = metrics_for_targets(np.roll(t, 1, axis=1), t)[0, 0]
        self.assertGreaterEqual(shifted[6], shifted[9])

    def test_undefined_short_domain_is_retained(self):
        self.assertTrue(np.isnan(metrics_for_targets(np.array([[3.]]), np.array([[2.]]))).all())

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            hierarchy_profiles(np.zeros((16, 2, 5)))
        with self.assertRaises(ValueError):
            metrics_for_targets(np.array([[1., -1]]), np.array([[1., 2]]))


if __name__ == "__main__":
    unittest.main()
