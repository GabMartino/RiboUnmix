"""Numerical parity of the browser playground against the authoritative generator."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import shutil
import subprocess
import unittest
import numpy as np
import pyarrow.parquet as pq
from bs4 import BeautifulSoup
import yaml
from Utils.synthetic_capture_features import capture_effects, fragment_features, mean_one
from run_synthetic_tasep_capture_bias import generating_means

ROOT=Path(__file__).resolve().parents[1]
MANUAL=ROOT/'Docs/TODO/RiboUnmix_synthetic_capture_data_manual.html'


def embedded():
    soup=BeautifulSoup(MANUAL.read_text(),'html.parser')
    return json.loads(soup.find(id='capture-lab-data').string),soup.find(id='capture-lab-engine').string


def run_browser_engine(payload,engine,requests,noise=False):
    bridge=r'''
const fs=require('node:fs'),vm=require('node:vm');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
vm.runInThisContext(input.engine);
const results=input.requests.map(q=>{
 const r=CaptureLab.compute(input.payload,q.example,q.options);
 return {c:r.c,h:r.h,raw:r.raw,mask:r.mask,geometric:r.geometric,arithmetic:r.arithmetic,
 weights:r.weights,replicas:r.replicas,baseline:r.baseline,q:r.q,
 biology:r.biology,expected:r.expected,expectedReplicas:r.expectedReplicas};
});
let noise=null;
if(input.noise){
 const rng=CaptureLab.random(271828),a=Array.from({length:100000},()=>CaptureLab.nb2(4,0.1,rng));
 const mean=a.reduce((s,v)=>s+v,0)/a.length;
 const variance=a.reduce((s,v)=>s+(v-mean)**2,0)/a.length;
 const poissonRng=CaptureLab.random(123),p=Array.from({length:100000},()=>CaptureLab.nb2(4,0,poissonRng));
 const pm=p.reduce((s,v)=>s+v,0)/p.length;
 noise={mean,variance,poissonMean:pm,poissonVariance:p.reduce((s,v)=>s+(v-pm)**2,0)/p.length,integer:a.every(Number.isInteger)};
}
process.stdout.write(JSON.stringify({results,noise}));
'''
    result=subprocess.run([shutil.which('node') or 'node','-e',bridge],input=json.dumps({'payload':payload,'engine':engine,'requests':requests,'noise':noise}),capture_output=True,text=True,timeout=45)
    if result.returncode:raise AssertionError(result.stderr)
    return json.loads(result.stdout)


def reference(payload,example,options):
    d=yaml.safe_load((ROOT/'config/experiment_designs/synthetic_capture_bias.yaml').read_text())
    o={'seed':20260930,'motifLength':3,'case':1,'strength':1,'motif5SD':1,'motif3SD':1,
       'eta5':0,'eta3':0,'etaJoint':0,'lengthSD':.35,'gcSD':.4,'gcLinear':1,'gcQuadratic':1,'gcCubic':1,
       'pairSD':.35,'rank':2,'shared':.5,'family':.35,'p0':.25,'concentration':1,'mixtureMode':'saved','fixedIndex':5,'lengthTilt':0,**options}
    c=copy.deepcopy(payload['banks'][f"{o['seed']}:{o['motifLength']}"])
    d['strength']=o['strength'];d['motif_length']=o['motifLength'];d['fixed_boundary']=payload['boundaries'][o['fixedIndex']]
    d['retention'].update(eta_5prime=o['eta5'],eta_3prime=o['eta3'],eta_joint=o['etaJoint'],shared_strength=o['shared'],family_strength=o['family'])
    for name,gain in [('theta5',o['motif5SD']),('theta3',o['motif3SD']),('length5',o['lengthSD']/.35),('length3',o['lengthSD']/.35)]:
        c[name]=(np.asarray(c[name])*gain).tolist()
    c['gc']=(np.asarray(c['gc'])*o['gcSD']/.4*np.array([o['gcLinear'],o['gcQuadratic'],o['gcCubic']])).tolist()
    for name in ['pair5','pair3']:c[name]=(np.asarray(c[name])[:,:o['rank'],:]*o['pairSD']/.35).tolist()
    c['feature_frequencies']['a_first']=o['p0']
    p=np.asarray(c['mixture_bank'][str(float(o['concentration']))])
    if o['mixtureMode']=='uniform':p=np.full((4,10),.1)
    if o['mixtureMode']=='one':p=np.zeros((4,10));p[:,o['fixedIndex']]=1
    lengths=np.asarray([u+3+v for u,v in payload['boundaries']]);p*=np.exp(o['lengthTilt']*(lengths-29.5)/1.5)
    p/=p.sum(axis=1,keepdims=True);c['mixtures']=p.tolist()
    ex=payload['examples'][example];f=fragment_features(ex['codons'],d)
    mechanism=copy.deepcopy(d['mechanisms'][o['case']-1])
    if o['rank']==0:
        mechanism['pair']=False
    capture,_=capture_effects(f,mechanism,d,c)
    raw=np.asarray(ex['K'])*capture
    return capture,mean_one(raw),f['complete_fragment_mask']


@unittest.skipUnless(shutil.which('node'),'Node is needed to execute the actual embedded JavaScript')
class PlaygroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.payload,cls.engine=embedded()

    def test_original_equations_all_examples_and_libraries(self):
        requests=[{'example':i,'options':{'case':b,'generation':'historical'}} for i in range(6) for b in range(1,5)]
        actual=run_browser_engine(self.payload,self.engine,requests)['results']
        for request,result in zip(requests,actual):
            with self.subTest(**request):
                c,h,mask=reference(self.payload,request['example'],request['options'])
                np.testing.assert_allclose(result['c'],c,rtol=2e-13,atol=2e-14)
                np.testing.assert_allclose(result['h'],h,rtol=2e-13,atol=2e-14)
                np.testing.assert_array_equal(result['mask'],mask)

    def test_changed_parameters_and_coefficient_banks(self):
        requests=[]
        for b in range(1,5):
            for k in [3,4]:
                requests.append({'example':1,'options':{'case':b,'seed':20261009,'motifLength':k,'strength':2.1,
                  'motif5SD':.6,'motif3SD':1.7,'eta5':-.8,'eta3':.5,'etaJoint':-.4,
                  'lengthSD':.7,'gcSD':.1,'gcLinear':-.8,'gcQuadratic':1.6,'gcCubic':0,
                  'pairSD':.2,'rank':1,'shared':.2,'family':1.2,'p0':.35,'concentration':.25,'lengthTilt':.7,'fixedIndex':9}})
        for b in [2,3]:
            for mode in ['uniform','one']:
                requests.append({'example':0,'options':{'case':b,'mixtureMode':mode,'fixedIndex':1,'rank':0}})
        for request in requests:
            request['options']['generation']='historical'
        actual=run_browser_engine(self.payload,self.engine,requests)['results']
        for request,result in zip(requests,actual):
            with self.subTest(**request):
                c,h,_=reference(self.payload,request['example'],request['options'])
                np.testing.assert_allclose(result['c'],c,rtol=2e-13,atol=2e-14)
                np.testing.assert_allclose(result['h'],h,rtol=2e-13,atol=2e-14)

    def test_neutral_limit_shared_bias_and_pooling(self):
        requests=[{'example':0,'options':{'case':b,'strength':0,'generation':'historical'}} for b in range(1,5)]
        requests.append({'example':0,'options':{'case':4,'motif5SD':0,'motif3SD':0,'family':0,'shared':1.2,'generation':'historical'}})
        actual=run_browser_engine(self.payload,self.engine,requests)['results']
        K=np.asarray(self.payload['examples'][0]['K'])
        for b,r in enumerate(actual[:4]):
            np.testing.assert_allclose(r['h'],np.tile(mean_one(K),(4,1)),atol=2e-14)
            np.testing.assert_allclose(r['c'],[.25,.25,.5,.0625][b],atol=2e-15)
        r=actual[-1];h=np.asarray(r['h'])
        np.testing.assert_allclose(h,np.tile(h[0],(4,1)),atol=2e-14)
        self.assertGreater(np.linalg.norm(h[0]-K),.1)
        np.testing.assert_allclose(r['geometric'],h[0],atol=2e-14)
        np.testing.assert_allclose(r['arithmetic'],h[0],atol=2e-14)

    def test_probability_and_budget_invariants_at_extreme_controls(self):
        requests=[{'example':2,'options':{'case':b,'strength':4,'motif5SD':3,'motif3SD':3,'lengthSD':1.5,
            'gcSD':1.5,'pairSD':1.5,'eta5':-4,'eta3':4,'etaJoint':-4,'shared':2,'family':2,'p0':.05,'generation':'historical'}} for b in range(1,5)]
        for r in run_browser_engine(self.payload,self.engine,requests)['results']:
            c=np.asarray(r['c']);h=np.asarray(r['h'])
            self.assertTrue(np.all(np.isfinite(c)&(c>0)&(c<=1)))
            self.assertTrue(np.all(np.isfinite(h)&(h>0)))
            np.testing.assert_allclose(h.mean(axis=1),1,atol=2e-14)
            np.testing.assert_allclose(np.asarray(r['weights']).sum(axis=1),1,atol=2e-15)

    def test_current_means_match_tasep_generator(self):
        """Both actual replica means match the generator; no captured-product division."""
        requests=[{'example':i,'options':{'case':b,'depth':exposure}}
                  for i in range(6) for b in range(1,5) for exposure in [.25,2,20]]
        actual=run_browser_engine(self.payload,self.engine,requests)['results']
        for request,result in zip(requests,actual):
            with self.subTest(**request):
                ex=self.payload['examples'][request['example']]
                q=np.asarray(ex['q_replicas'])
                c,_,mask=reference(self.payload,request['example'],request['options'])
                expected=np.stack([generating_means(q,curve,request['options']['depth'],[1,1])
                                   for curve in c])
                np.testing.assert_allclose(result['expectedReplicas'],expected,rtol=2e-13,atol=2e-14)
                np.testing.assert_allclose(result['expected'],expected.mean(axis=1),rtol=2e-13,atol=2e-14)
                np.testing.assert_allclose(result['h'],q.mean(axis=0)*c,rtol=2e-13,atol=2e-14)
                np.testing.assert_array_equal(result['mask'],mask)

    def test_current_neutral_capture_preserves_loss_and_zeros(self):
        requests=[{'example':0,'options':{'case':b,'strength':0,'depth':20}} for b in range(1,5)]
        q=np.asarray(self.payload['examples'][0]['q_replicas'])
        for baseline,r in zip([.25,.25,.5,.0625],run_browser_engine(self.payload,self.engine,requests)['results']):
            np.testing.assert_allclose(r['expectedReplicas'],np.tile(20*baseline*q,(4,1,1)),atol=2e-14)
            np.testing.assert_allclose(np.asarray(r['expected']).mean(axis=1),20*baseline,atol=2e-14)
        payload=copy.deepcopy(self.payload)
        for replica in payload['examples'][0]['q_replicas']:
            replica[4]=0
        r=run_browser_engine(payload,self.engine,[{'example':0,'options':{'noise':True}}])['results'][0]
        self.assertEqual([replica[4] for replica in r['replicas']],[0,0])
        self.assertTrue(np.all(np.asarray(r['expectedReplicas'])[:,:,4]==0))

    def test_embedded_replicas_are_actual_saved_occupancies(self):
        """Check the embedded units directly against raw O, independently of browser math."""
        selected={ex['id']:ex for ex in self.payload['examples']}
        found=set()
        source=ROOT/'Datasets/Synthetic_data/artificial_ground_truth_tasep_occupancy_replicates.parquet'
        for batch in pq.ParquetFile(source).iter_batches(columns=['sample','transcript_id','rib_profile'],batch_size=64):
            for sample,tid,profile in zip(*batch.columns):
                tid=tid.as_py()
                if tid not in selected:
                    continue
                replica={'replicate_1_mean_psite_occupancy':0,'replicate_2_mean_psite_occupancy':1}[sample.as_py()]
                raw=profile.values.to_numpy(zero_copy_only=False)
                np.testing.assert_allclose(selected[tid]['q_replicas'][replica],raw/raw.mean(),rtol=2e-14,atol=2e-14)
                self.assertAlmostEqual(selected[tid]['raw_occupancy_means'][replica],raw.mean())
                found.add((tid,replica))
            if len(found)==2*len(selected):
                break
        self.assertEqual(len(found),12)
        self.assertTrue(all(not np.array_equal(ex['q_replicas'][0],ex['q_replicas'][1]) for ex in selected.values()))

    def test_count_sampler_moments_and_reproducibility(self):
        requests=[{'example':0,'options':{'noise':True,'library':1,'case':3,'noiseSeed':7}}]*2
        out=run_browser_engine(self.payload,self.engine,requests,noise=True)
        self.assertEqual(out['results'][0]['replicas'],out['results'][1]['replicas'])
        stats=out['noise'];self.assertTrue(stats['integer'])
        self.assertLess(abs(stats['mean']-4),.04)
        self.assertLess(abs(stats['variance']-5.6),.12)
        self.assertLess(abs(stats['poissonMean']-4),.04)
        self.assertLess(abs(stats['poissonVariance']-4),.12)


if __name__=='__main__':unittest.main()
