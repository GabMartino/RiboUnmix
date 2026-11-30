"""Tests for the compact, existing-K capture generator."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit
import yaml
from Utils.synthetic_capture_features import capture_effects,fragment_features,make_coefficients,mean_one,motif_names,sample_nb2,stable_seed
from run_synthetic_capture_bias import DEFAULT_DESIGN,prepare,verify


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.d=yaml.safe_load(DEFAULT_DESIGN.read_text())
        self.codons=["ATG","GCC","AAC","TTC","CGA","GGT","AAA"]*8
        self.c=make_coefficients(self.d,self.d['feature_frequencies'])

    def test_coordinates_and_internal_tga(self):
        self.codons[10]='TGA'
        f=fragment_features(self.codons,self.d);seq=''.join(self.codons)
        valid=f['complete_fragment_mask'];self.assertEqual(np.flatnonzero(valid)[[0,-1]].tolist(),[5,len(self.codons)-7])
        motifs=motif_names(3)
        for (u,v),(a,b,gc) in f['fields'].items():
            for j,i in enumerate(np.flatnonzero(valid)):
                s=seq[3*i-u:3*i+3+v]
                self.assertEqual(motifs[a[j]],s[:3]);self.assertEqual(motifs[b[j]],s[-3:])
                self.assertEqual(gc[j],(s.count('G')+s.count('C'))/len(s))

    def test_zero_strength_and_short_profiles(self):
        self.d['strength']=0.
        for cs in (self.codons,['ATG','GCC','AAA']):
            f=fragment_features(cs,self.d)
            for m in self.d['mechanisms']:
                cap,logs=capture_effects(f,m,self.d,self.c)
                np.testing.assert_allclose(logs,0,atol=1e-15)
                self.assertTrue(np.all((cap>0)&(cap<=1)))

    def test_length_gc_pair_formula(self):
        f=fragment_features(self.codons,self.d)
        cap,_=capture_effects(f,self.d['mechanisms'][2],self.d,self.c)
        i=int(np.flatnonzero(f['complete_fragment_mask'])[3]);expected=0.
        for j,(u,v) in enumerate(self.d['candidate_boundaries']):
            a,b,gc=[x[3] for x in f['fields'][u,v]];x=2*gc-1
            c=self.c
            z=c['theta5'][0][a]+c['theta3'][0][b]
            z+=(u+3+v-29.5)/1.5*(c['length5'][0][a]+c['length3'][0][b])
            z+=sum(c['gc'][0][k-1]*x**k for k in (1,2,3))
            z+=sum(c['pair5'][0][k][a]*c['pair3'][0][k][b] for k in range(2))
            expected+=c['mixtures'][0][j]*expit(z)
        self.assertAlmostEqual(cap[0,i],expected,places=14)

    def test_family_factors(self):
        f=fragment_features(self.codons,self.d)
        ordinary,_=capture_effects(f,self.d['mechanisms'][0],self.d,self.c)
        family,_=capture_effects(f,self.d['mechanisms'][3],self.d,self.c)
        ratio=family/ordinary
        np.testing.assert_allclose(ratio[0],ratio[1]);np.testing.assert_allclose(ratio[2],ratio[3])
        self.assertFalse(np.allclose(ratio[0],ratio[2]))

    def test_nb2_statistics_and_streams(self):
        mu=np.full(200_000,4.)
        a=sample_nb2(mu,.1,stable_seed(42,'rep1'));b=sample_nb2(mu,.1,stable_seed(42,'rep2'))
        self.assertLess(abs(a.mean()-4),.03);self.assertLess(abs(a.var()-5.6),.08)
        self.assertLess(abs(np.corrcoef(a,b)[0,1]),.015)
        np.testing.assert_array_equal(a,sample_nb2(mu,.1,stable_seed(42,'rep1')))
        np.testing.assert_array_equal(sample_nb2(np.full(20,1e-10),.1,7),0)

    def test_existing_K_exports_subset_and_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);ks=[];seq=[]
            for i in range(5):
                cs=self.codons[:20+i];tid=f'tx{i}'
                # K deliberately has unrelated shape: expected counts must use K.
                k=mean_one(np.linspace(1,9,len(cs))**2)
                ks.append({'transcript_id':tid,'sample':'kinetics_target','rib_profile':k.tolist()})
                seq.append({'transcript_id':tid,'codons':cs+(['TA'] if i==4 else ['TAA'])})
            pq.write_table(pa.Table.from_pylist(ks),p/'K.parquet');pq.write_table(pa.Table.from_pylist(seq),p/'seq.parquet')
            self.d['inputs']={'kinetics':str(p/'K.parquet'),'sequences':str(p/'seq.parquet')}
            self.d['reads_per_codon']=[2.0]
            design=p/'design.yaml';design.write_text(yaml.safe_dump(self.d))
            full=p/'full';subset=p/'subset'
            m=prepare(design,full,flush_transcripts=2);prepare(design,subset,limit=2,flush_transcripts=1)
            verify(full)
            self.assertFalse(m['smoke_only']);self.assertEqual(m['count_files'],17)
            self.assertTrue((full/'K.parquet').is_symlink())
            self.assertEqual(m['partial_terminal_records'],[{'transcript_id':'tx4','omitted_terminal_fragment':'TA'}])
            for file in (subset/'2_per_codon').glob('*.parquet'):
                rows=pq.read_table(full/'2_per_codon'/file.name).to_pylist()
                self.assertEqual(pq.read_table(file).to_pylist(),[r for r in rows if r['transcript_id'] in {'tx0','tx1'}])
                for j in range(0,len(rows),3):
                    a,b,c=[np.array(x['rib_profile']) for x in rows[j:j+3]]
                    np.testing.assert_array_equal(c,(a+b)/2)
            # Independently replay a biased library using the existing K.
            name='artificial_proposal1_end_motifs_capture_A1'
            f=fragment_features(seq[0]['codons'][:-1],self.d)
            cap,_=capture_effects(f,self.d['mechanisms'][0],self.d,self.c)
            mu=2*mean_one(np.array(ks[0]['rib_profile'])*cap[0])
            seed=stable_seed(42,self.d['study_id'],name,1.0,2.0,'tx0',0)
            expected=np.random.Generator(np.random.PCG64(seed)).negative_binomial(10,10/(10+mu))
            actual=pq.read_table(full/'2_per_codon'/f'{name}_psite_counts_2_per_codon.parquet').to_pylist()[0]['rib_profile']
            np.testing.assert_array_equal(actual,expected)
            with self.assertRaises(FileExistsError):prepare(design,full)
            (full/'bias_profile/coefficients.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Changed output'):verify(full)


if __name__=='__main__':unittest.main()
