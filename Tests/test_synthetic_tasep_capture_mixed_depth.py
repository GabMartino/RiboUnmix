"""Algebraic invariants for heterogeneous exposure pooling; no model fitting."""
import unittest
import numpy as np
from analyses.analyze_synthetic_tasep_capture_mixed_depth import (
    EXPOSURES, depth_assignments, mix_profiles, pooled_profiles, adjusted_count_pools,
)


class MixedDepthTests(unittest.TestCase):
    def test_fixed_size_and_balanced_rotations(self):
        a=depth_assignments()
        self.assertEqual(a.shape,(4,16,2))
        np.testing.assert_array_equal(np.sort(a[:3],axis=0),np.broadcast_to(np.arange(3)[:,None,None],(3,16,2)))
        for p in range(3):
            np.testing.assert_array_equal(a[p,:,0],a[p,:,1])
            for family in a[p,:,0].reshape(4,4):
                self.assertEqual(set(family),{0,1,2})
        self.assertTrue(np.all(a[3,:,0]!=a[3,:,1]))

    def test_selection_uses_one_count_vector_per_cell(self):
        counts=np.arange(3*16*2*7).reshape(3,16,2,7).astype(float)
        for a in depth_assignments():
            selected=mix_profiles(counts,a,False)
            for s in range(16):
                for r in range(2):
                    np.testing.assert_array_equal(selected[s,r],counts[a[s,r],s,r])

    def test_hierarchy_equals_direct_mean(self):
        x=np.arange(16*2*9).reshape(16,2,9).astype(float)
        result=pooled_profiles(x)
        self.assertEqual(result.shape,(21,9))
        for f in range(4):
            np.testing.assert_allclose(result[16+f],x[4*f:4*f+4].mean(axis=(0,1)))
        np.testing.assert_allclose(result[20],x.mean(axis=(0,1)))

    def test_known_exposure_recovers_equal_biological_average(self):
        q=np.array([[.25,1.,1.75],[1.5,.5,1.]])
        capture=np.linspace(.15,.8,48).reshape(16,3)
        biological=capture[:,None,:]*q[None,:,:]
        means=EXPOSURES[:,None,None,None]*biological[None,:,:,:]
        truth=pooled_profiles(biological)
        for a in depth_assignments():
            np.testing.assert_allclose(pooled_profiles(mix_profiles(means,a,True)),truth)
        a=depth_assignments()[3]
        raw=pooled_profiles(mix_profiles(means,a,False))
        self.assertFalse(np.allclose(raw[0]/raw[0].mean(),truth[0]/truth[0].mean()))

    def test_positive_adjustment_preserves_zero_support(self):
        counts=np.arange(3*16*2*5).reshape(3,16,2,5).astype(float)%5
        counts[:,:,:,2]=0
        for a in depth_assignments():
            raw=mix_profiles(counts,a,False)
            corrected=mix_profiles(counts,a,True)
            np.testing.assert_array_equal(raw==0,corrected==0)
            np.testing.assert_array_equal(pooled_profiles(raw)==0,pooled_profiles(corrected)==0)
            np.testing.assert_array_equal(pooled_profiles(raw)[20]==0,(raw==0).all(axis=(0,1)))

    def test_count_shapes_are_not_silently_broadcast(self):
        with self.assertRaises(ValueError):
            pooled_profiles(np.zeros((17,2,3)))
        with self.assertRaises(ValueError):
            mix_profiles(np.zeros((3,16,1,3)),depth_assignments()[0],False)

    def test_adjusted_ties_are_exact_not_addition_order_dependent(self):
        raw=np.zeros((16,2,3))
        a=depth_assignments()[3]
        # Build columns with identical integer numerator 240 using different
        # depth cells and insertion orders; all grand means must tie exactly.
        w=np.array([80,10,1])[a]
        for i,weight in enumerate([80,10,1]):
            s,r=np.argwhere(w==weight)[0]
            raw[s,r,i]=240//weight
        result=adjusted_count_pools(raw,a)
        np.testing.assert_array_equal(result[-1],np.repeat(240/32/20,3))
        np.testing.assert_allclose(result,pooled_profiles(raw/EXPOSURES[a][...,None]),rtol=1e-14)


if __name__=="__main__":
    unittest.main()
