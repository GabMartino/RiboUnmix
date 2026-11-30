"""Independent algebra/edge-case checks for the retrospective diagnostics."""
import numpy as np
import pandas as pd
from scipy.stats import nbinom

from analyses.analyze_ribounmix import paired_gene_interval
from analyses.analyze_ribounmix_offline_diagnostics import (
    center, contrast_metrics, nb_loss, normalize, paired_interval, readouts,
)
from run_synthetic_tasep_capture_bias import generating_means


def test_shape_and_raw_arithmetic_are_distinct_and_scale_behaves_correctly():
    profiles = np.array([[1., 3.], [6., 2.]])
    result = readouts(profiles, np.array([.5, .5]))
    np.testing.assert_allclose(result["A_shape"], [1., 1.])
    np.testing.assert_allclose(result["A_raw"], [7/6, 5/6])
    scaled = readouts(profiles * np.array([[100.], [.01]]), np.array([.5, .5]))
    np.testing.assert_allclose(scaled["A_shape"], result["A_shape"])
    np.testing.assert_allclose(scaled["G"], result["G"])
    assert not np.allclose(scaled["A_raw"], result["A_raw"])


def test_native_geometric_identity_with_unequal_weights_and_amplitudes():
    weights = np.array([.2, .3, .5])
    L = np.array([.3, 1., 2.7, .6])
    raw = np.array([[2., -1., 3., .4], [-.2, 1., -.7, 2.], [.3, .6, .2, -1.]])
    delta = center(raw - weights @ raw)
    gamma = np.exp(delta)
    means = np.array([.1, 20., 3.])[:, None] * L * gamma
    np.testing.assert_allclose(readouts(means, weights)["G"], normalize(L), atol=1e-14)
    np.testing.assert_allclose(weights @ delta, 0, atol=1e-14)


def test_geometric_zero_limit_and_impossible_normalization():
    x = np.array([[0., 2., 8.], [5., 0., 2.]])
    result = readouts(x, np.array([.5, .5]))
    np.testing.assert_allclose(result["G"], [0, 0, 3])
    assert np.isnan(readouts(np.array([[0., 2.], [1., 0.]]), np.array([.5, .5]))["G"]).all()
    np.testing.assert_allclose(readouts(x, np.array([0., 1.]))["G"], normalize(x[1]))
    assert np.isnan(normalize(np.zeros(2))).all()


def test_replica_means_precede_shape_normalization():
    q = np.array([[1., 3.], [5., 1.]])
    c = np.array([.2, .8])
    mean = generating_means(q, c, 20., [1., 4.]).mean(axis=0)
    np.testing.assert_allclose(mean, 10 * (q[0] + 4*q[1]) * c)
    assert not np.allclose(normalize(mean), (normalize(q[0]*c)+normalize(q[1]*c))/2)


def test_contrasts_remove_shared_biology_and_scalar_amplitude():
    gamma = np.array([[1., 2., 4., .5], [4., 2., 1., 1.]])
    q = np.array([2., 1., 3., 2.])
    mu = np.array([.1, 400.])[:, None] * q * gamma
    truth = q * gamma
    names = ["artificial_tasep_x_capture_A1", "artificial_tasep_x_capture_B1"]
    result = contrast_metrics(gamma, mu, truth, gamma, names)[0]
    assert result["log_rmse"] < 1e-14
    assert result["mu_contrast_residual"] < 1e-14
    assert result["capture_contrast_residual"] < 1e-14
    assert abs(result["pcc"]-1) < 1e-14
    unity = contrast_metrics(np.ones_like(gamma), np.ones_like(mu), truth, gamma, names)[0]
    assert np.isnan(unity["pcc"])
    assert unity["log_rmse"] == unity["zero_log_rmse"]


def test_log_contrasts_use_documented_positive_support_without_pseudocount():
    x = np.array([[0., 2., 4.], [0., 4., 1.]])
    result = contrast_metrics(x, x, x, x, ["x_capture_A1", "x_capture_A2"])[0]
    assert result["excluded_positions"] == 1
    assert result["positive_support_positions"] == 2
    assert result["log_rmse"] == 0


def test_nb_matches_independent_scipy_probability():
    counts = np.array([[0., 1., 2., 100.], [1., 3., 5., 10.]])
    means = np.array([.01, 3., 6., 42.])
    alpha = np.full(4, .1)
    reference = -nbinom.logpmf(counts, 1/alpha, 1/(1+alpha*means)).mean()
    np.testing.assert_allclose(nb_loss(counts, np.log(means), alpha), reference, atol=1e-12)


def test_vectorized_gene_bootstrap_matches_existing_evaluator():
    a = pd.DataFrame({"transcript_id": list("abcdefg"), "gene_id": list("ABCDEFG"),
                      "x": [0., 1., np.nan, 6., 5., 8., 12.]})
    b = pd.DataFrame({"transcript_id": list("abcdefg"), "x": [1., 2., 3., 4., 5., 6., 7.]})
    expected = paired_gene_interval(a, b, "x", draws=1000)
    actual = paired_interval((a.x-b.x).to_numpy())
    np.testing.assert_array_equal(actual[:3], expected)
    assert actual[3] == 6


if __name__ == "__main__":
    import unittest
    suite = unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in list(globals().items())
                               if name.startswith("test_") and callable(fn))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
