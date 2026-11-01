#!/usr/bin/env python3
"""Independent scalar audit of mixed-depth scores and zero fractions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr
import yaml
from analyses.analyze_synthetic_tasep_capture_hierarchy import load_kinetics, load_sequences
from Utils.synthetic_capture_features import fragment_features, capture_effects


def verify(analysis: Path, output: Path, data: Path, n: int=32) -> dict:
    design=json.loads((analysis/'design.json').read_text())
    manifest=json.loads((data/'manifest.json').read_text())
    capture_design=yaml.safe_load((data/'capture_design.yaml').read_text())
    coefficients=json.loads((data/'bias_profile/coefficients.json').read_text())
    sequences=load_sequences(ROOT/capture_design['inputs']['sequences'])
    refs=next(pq.ParquetFile(data/'biological_references.parquet').iter_batches(batch_size=n)).to_pylist()
    ids=[r['transcript_id'] for r in refs]
    k=load_kinetics(data/'artificial_ground_truth_kinetics_target_mean_one.parquet')
    with np.load(analysis/'per_transcript.npz',allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['transcript_ids'][:n],ids)
        metrics=stored['metrics'][:n].copy()
        zeros=stored['zero_fractions'][:n].copy()
        high=stored['high_depth_read_share'][:n].copy()
    raw_sources=[]
    for e in [.25,2.,20.]:
        label='exposure_'+format(e,'.12g').replace('.','p')
        libraries=[]
        for dataset in manifest['datasets'][1:]:
            source=next(pq.ParquetFile(data/label/f'{dataset}_psite_counts_{label}.parquet').iter_batches(batch_size=n*3)).to_pydict()
            np.testing.assert_array_equal(source['transcript_id'][::3],ids)
            libraries.append(source['rib_profile'])
        raw_sources.append(libraries)
    errors={m:0. for m in ['pcc','spearman','rmse','top10_recall','top10_precision']}
    comparisons=0
    for j,ref in enumerate(refs):
        tid=ref['transcript_id'];mask=np.asarray(ref['complete_fragment_mask'],bool)
        dna=sequences[tid]
        features=fragment_features([dna[i:i+3] for i in range(0,len(dna),3)],capture_design)
        capture=np.concatenate([capture_effects(features,m,capture_design,coefficients)[0] for m in capture_design['mechanisms']])
        q=np.asarray([ref['q_rep1'],ref['q_rep2']])
        for p,exposures in enumerate(design['assigned_exposures']):
            x=np.array([[raw_sources[[.25,2.,20.].index(e)][s][3*j+r] for r,e in enumerate(pair)] for s,pair in enumerate(exposures)])
            rates=q[None,:,:]*capture[:,None,:]
            e=np.asarray(exposures)
            inputzeros=(x[:,:,mask]==0).mean(axis=2)
            reads=x[:,:,mask].sum(axis=2)
            np.testing.assert_allclose(high[j,p],reads[e==20].sum()/reads.sum(),rtol=1e-13)
            for method in range(2):
                # A scalar integer sum provides an independent exact-rational
                # tie reference for Y/E: weights are 80,10,1 in units 1/20.
                count=x if method==0 else x*np.rint(20/e).astype(np.int64)[:,:,None]
                expected=rates*e[:,:,None] if method==0 else rates
                for layer,vectors in enumerate([count,expected]):
                    # Direct summation, independent of the analyzer's hierarchy helpers.
                    cases=[(0,(vectors[0,0]+vectors[0,1])/2),
                           (16,sum(vectors[s,r] for s in range(4) for r in range(2))/8),
                           (20,sum(vectors[s,r] for s in range(16) for r in range(2))/32)]
                    for group,prediction in cases:
                        if layer==0 and method==1:prediction=prediction/20
                        v=prediction[mask]
                        if layer==0:
                            iz=inputzeros[0].mean() if group==0 else inputzeros[:4].mean() if group==16 else inputzeros.mean()
                            np.testing.assert_allclose(zeros[j,p,group],[iz,(v==0).mean()],atol=1e-14)
                        for target_idx,truth in enumerate([np.asarray(ref['q_bar'])[mask],k[tid][mask]]):
                            selected=v>np.quantile(v,.9);target_high=truth>np.quantile(truth,.9)
                            truepos=(selected&target_high).sum()
                            calc={'pcc':pearsonr(v,truth).statistic,'spearman':spearmanr(v,truth).statistic,
                                  'rmse':np.sqrt(np.mean((v/v.mean()-truth/truth.mean())**2)),
                                  'top10_recall':truepos/target_high.sum() if target_high.any() else np.nan,
                                  'top10_precision':truepos/selected.sum() if selected.any() else np.nan}
                            for metric,value in calc.items():
                                saved=metrics[j,p,method,layer,target_idx,group,design['metrics'].index(metric)]
                                np.testing.assert_allclose(saved,value,rtol=2e-12,atol=2e-12,equal_nan=True,
                                    err_msg=f'{tid}, panel={p}, method={method}, layer={layer}, group={group}, target={target_idx}, metric={metric}')
                                if np.isfinite(value):errors[metric]=max(errors[metric],abs(float(saved-value)))
                            comparisons+=1
    result=dict(status='passed',transcripts=n,selection='First reference-order transcripts, no score selection',
                scalar_score_cases=comparisons,max_absolute_errors=errors,
                implementation='Separate direct source reading, scalar sums, scipy pearsonr and spearmanr, quantile sets',
                zero_fractions_checked=True,depth20_read_share_checked=True,
                limits='Finite float64 checks; peak matching shared helper unit tests, not independently reimplemented here')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path,default=ROOT/'Datasets/Synthetic_tasep_capture_data')
    a=p.parse_args()
    print(json.dumps(verify(a.analysis.resolve(),a.output.resolve(),a.data.resolve()),indent=2))
