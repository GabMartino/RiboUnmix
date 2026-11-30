"""Small independent invariants for the targeted CDS-only feasibility study."""
import numpy as np
from analyses.analyze_ribounmix_cds_feasibility import metric_matrix
from analyses.analyze_ribounmix_tasep_quality import profile_metrics
from analyses.analyze_ribounmix_offline_diagnostics import readouts, normalize
from run_synthetic_tasep_capture_bias import generating_means, sample_counts

def test_oracle_uses_mean_of_replicas_and_removes_capture():
    q=np.array([[.4,1.,2.,.6],[.2,1.6,1.4,.8]])
    c=np.array([[.2,.5,.03,.8],[.4,.1,.4,.7]])
    lam=np.stack([generating_means(q,x,20,[1.,1.]).mean(0) for x in c])
    np.testing.assert_allclose(lam,20*q.mean(0)*c,rtol=2e-15)
    np.testing.assert_allclose(normalize(np.array([.3,.7])@(lam/c)),normalize(q.mean(0)),atol=1e-14)

def test_count_control_preserves_expected_not_observed_total():
    q=np.array([[.4,1.,2.,.6],[.2,1.6,1.4,.8]])
    old=generating_means(q,np.array([.2,.5,.03,.8]),20,[1.,1.])
    mask=np.array([False,True,True,False])
    new=old[:,mask].mean(1,keepdims=True)*q/q[:,mask].mean(1,keepdims=True)
    np.testing.assert_allclose(new[:,mask].sum(1),old[:,mask].sum(1))
    y=sample_counts(new,.1,42)
    assert np.issubdtype(y.dtype,np.integer)
    assert not np.array_equal(new[:,mask].sum(1),y[:,mask].sum(1))

def test_ambiguity_preserves_products_and_ratios_but_not_probability_bound():
    q=np.array([.5,1.,1.5]);c=np.array([[.9,.8,.9],[.2,.3,.4]])
    u=np.array([.5,1.,1.5]);a=np.mean(q*u);qp=q*u/a;cp=a*c/u
    assert abs(qp.mean()-1)<1e-15
    np.testing.assert_allclose(qp*cp,q*c)
    np.testing.assert_allclose(cp[0]/cp[1],c[0]/c[1])
    assert not np.allclose(q,qp)
    assert cp.max()>1 # positivity alone does not establish physical capture validity.

def test_scale_duplicate_and_split_have_different_meanings():
    x=np.array([[1.,3.,2.],[3.,.5,1.]])
    v=np.array([.3,.7]);base=readouts(x,v)
    scaled=readouts(x*np.array([[10.],[1.]]),v)
    np.testing.assert_allclose(base['A_shape'],scaled['A_shape'])
    assert not np.allclose(base['A_raw'],scaled['A_raw'])
    duplicated=np.concatenate((x,x[:1]));split=readouts(duplicated,np.array([.15,.7,.15]))
    for name in base:np.testing.assert_allclose(base[name],split[name])
    extra=readouts(duplicated,np.array([.3,.7,.3])/1.3)
    assert not np.allclose(base['A_shape'],extra['A_shape'])

def test_vectorized_metrics_keep_exact_ties_and_undefined_values():
    x=np.array([[1.,1.,2.,3.],[1.,1.,1.,1.],[4.,2.,1.,1.]])
    y=np.array([2.,1.,1.,3.]);actual=metric_matrix(x,y)
    for j,row in enumerate(x):
        expected=profile_metrics(row,y)
        for name,values in actual.items():np.testing.assert_allclose(values[j],expected[name],atol=1e-14,equal_nan=True)

if __name__=='__main__':
    import unittest
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in list(globals().items()) if name.startswith('test_'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
