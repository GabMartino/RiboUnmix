"""Small exact-support tests for the post-hoc capture-boundary audit."""
from pathlib import Path
import unittest

import numpy as np
import yaml

from analyses.audit_synthetic_capture_boundaries import log_shape, profile_metrics, window_masks
from analyses.review_synthetic_capture_results import reference_profiles
from Utils.synthetic_capture_features import fragment_features, mean_one


class CaptureBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "Datasets/Synthetic_capture_data/design.yaml"
        cls.design = yaml.safe_load(path.read_text())

    def test_geometry_and_edge_counts(self):
        masks = window_masks(100, self.design)
        self.assertEqual(np.flatnonzero(masks["complete_fragment"]).tolist(), list(range(5,94)))
        actual = fragment_features(["ATG"]*100, self.design)["complete_fragment_mask"]
        np.testing.assert_array_equal(actual, masks["complete_fragment"])
        self.assertTrue(masks["trim5"][94])  # Symmetric 5/5 retains one incomplete fragment.
        self.assertFalse(masks["complete_fragment"][94])

    def test_short_support_is_not_silently_extended(self):
        masks = window_masks(10, self.design)
        self.assertEqual(masks["complete_fragment"].sum(), 0)
        values = np.arange(1., 11.)
        metrics = profile_metrics(values, values, values, values, masks["trim20"])
        self.assertTrue(all(np.isnan(value) for value in metrics.values()))

    def test_boundary_error_can_be_detected_and_removed(self):
        K = mean_one(np.arange(1.,101.))
        L = K.copy(); L[:5] += 2.; L[-6:] += 2.
        masks = window_masks(100,self.design)
        full = profile_metrics(L,K,K,K,masks["full"])
        interior = profile_metrics(L,K,K,K,masks["complete_fragment"])
        self.assertLess(full["L_K_pcc"],1.)
        self.assertAlmostEqual(interior["L_K_pcc"],1.)
        self.assertEqual(interior["L_K_rmse_saved"],0.)

    def test_saved_scale_is_distinct_from_window_rescaling(self):
        K = np.array([1.,2.,3.,4.]); L=2*K
        metrics = profile_metrics(L,K,K,K,np.ones(4,dtype=bool))
        self.assertGreater(metrics["L_K_rmse_saved"],0.)
        self.assertEqual(metrics["L_K_rmse_window_mean_one"],0.)
        self.assertAlmostEqual(metrics["L_K_pcc"],1.)

    def test_reference_distortion_identity_survives_restriction(self):
        K=mean_one(np.array([1.,2.,3.,4.,2.]))
        capture=np.array([[.2,.7,.1,.6,.4],[.8,.2,.9,.3,.4]])
        expected=mean_one(K*capture)
        H,_=reference_profiles(expected)
        mask=np.array([False,True,True,True,False])
        np.testing.assert_allclose(log_shape(H[mask])-log_shape(K[mask]),
                                   log_shape(capture[:,mask]).mean(0),atol=1e-14,rtol=0)

    def test_constant_correlations_remain_undefined(self):
        K=np.ones(10)
        metrics=profile_metrics(K,K,K,K,np.ones(10,dtype=bool))
        self.assertTrue(np.isnan(metrics["L_K_pcc"]))
        self.assertEqual(metrics["L_K_rmse_saved"],0.)


if __name__ == "__main__":
    unittest.main()
