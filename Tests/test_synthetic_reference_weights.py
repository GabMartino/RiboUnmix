import unittest
import numpy as np

from analyses.audit_synthetic_reference_weights import center_scores, optimum_weights, reference_shape


class ReferenceWeightsTests(unittest.TestCase):
    def test_common_pattern_and_library_constants_are_removed(self):
        scores=np.arange(12,dtype=float).reshape(3,4)**2
        pi=np.array([.2,.3,.5])
        g=center_scores(scores,pi)
        np.testing.assert_allclose(pi@g,0,atol=1e-13)
        np.testing.assert_allclose(g.mean(1),0,atol=1e-13)
        changed=scores+np.array([.2,-.4,.3,.5])+np.array([1.,2.,-1.])[:,None]
        np.testing.assert_allclose(center_scores(changed,pi),g,atol=1e-13)

    def test_projection_rank(self):
        d,n=3,4;pi=np.array([.2,.3,.5])
        projection=np.column_stack([center_scores(np.eye(d*n)[i].reshape(d,n),pi).ravel() for i in range(d*n)])
        self.assertEqual(np.linalg.matrix_rank(projection),(d-1)*(n-1))

    def test_regauging_preserves_library_shapes(self):
        h=np.array([[.5,1.,1.5],[1.5,.5,1.],[1.,1.5,.5]])
        pi=np.array([.2,.3,.5]);g=center_scores(np.log(h),pi)
        L=reference_shape(h,pi)
        new_pi=np.array([.5,.4,.1]);b=new_pi@g
        new_L=L*np.exp(b);new_L/=new_L.mean()
        new_g=g-b
        reconstructed=new_L*np.exp(new_g)
        reconstructed/=reconstructed.mean(1,keepdims=True)
        np.testing.assert_allclose(reconstructed,h,atol=1e-14)
        np.testing.assert_allclose(new_L,reference_shape(h,new_pi),atol=1e-14)

    def test_simplex_optimum_known_interior_and_boundary(self):
        pi,_=optimum_weights(np.diag([1.,4.]))
        np.testing.assert_allclose(pi,[.8,.2],atol=1e-7)
        pi,_=optimum_weights(np.array([[1.,2.],[2.,5.]]))
        np.testing.assert_allclose(pi,[1.,0.],atol=1e-7)


if __name__=="__main__":unittest.main()
