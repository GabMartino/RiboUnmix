#!/usr/bin/env python3
"""Independent bounded verification of new feasibility evidence (no training)."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from analyses.ribounmix_v2_feasibility_common import context,oracle_rows,digest
from analyses.analyze_ribounmix_v2_offline_diagnostics import prediction_groups,paired_interval

def verify() -> dict:
    ctx=context();out=ROOT/ctx['cfg']['output'];dest=out/'offline'
    provenance=json.loads((dest/'provenance.json').read_text())
    for item in provenance['inputs']+provenance['outputs']:
        assert digest(ROOT/item['path'])==item['sha256'],item['path']
    # All oracle data used below must match the authenticated parent snapshot/generator.
    snap=json.loads((ctx['snapshot']/'snapshot.json').read_text())
    required={'capture_design.yaml','capture_coefficients.json','folds.json','sequences.parquet','evaluation_truth.parquet','dataset_encoding.yaml'}
    for item in snap['files']:
        if item['path'] in required:assert digest(ctx['snapshot']/item['path'])==item['sha256']
    generator=ROOT/ctx['cfg']['capture'];gm=json.loads((generator/'manifest.json').read_text())
    for name in ('biological_references.parquet','artificial_ground_truth_kinetics_target_mean_one.parquet'):
        assert digest(generator/name)==gm['output_sha256'][name]
    for key in ('generator','capture_functions'):
        assert digest(Path(gm['source_paths'][key]))==gm['source_sha256'][key]
    order=pd.read_csv(dest/'bootstrap_gene_order.csv')
    assert len(order)==order.gene_id.nunique()==1920
    assert list(order.transcript_id)==sorted(order.transcript_id)
    np.testing.assert_array_equal(np.load(dest/'bootstrap_indices.npy'),np.random.default_rng(42).integers(1920,size=(1000,1920)))
    ids=sorted(order.transcript_id)[::192] # fixed ten genes; never selected by error.
    truth={r['transcript_id']:r for r in pq.read_table(ctx['snapshot']/'evaluation_truth.parquet',filters=[('transcript_id','in',ids)]).to_pylist()}
    oracle={r['transcript_id']:r for r in oracle_rows(ctx,set(ids))}
    saved=pd.read_parquet(dest/'oracle_per_transcript.parquet').set_index(['arm','weights','transcript_id','target'])
    max_error=0.;max_mean_residual=0.
    for arm in ('predicted_gamma_equal','predicted_gamma_score'):
        path=ctx['snapshot']/'runs'/ctx['tasks'][arm]['task_id']/'predictions/test_predictions.parquet'
        records=pq.read_table(path,filters=[('transcript_id','in',ids)]).to_pylist()
        for tid in ids:
            r=oracle[tid];mask=r['mask'];c=r['capture'][:,mask]
            byid={v['dataset_id']:v for v in records if v['transcript_id']==tid}
            cells=[byid[ctx['encoding'][n]] for n in ctx['names']]
            # Independent product path, instead of the analysis log-domain reconstruction.
            mu=np.stack([x['amplitude']*np.array(x['L_bio'])[mask]*np.array(x['gamma'])[mask] for x in cells])
            for weighting in ('uniform','score'):
                v=np.ones(16)/16 if weighting=='uniform' else np.array([ctx['tasks'][arm]['score_weights'][n] for n in ctx['names']])
                p=np.sum(v[:,None]*mu/c,axis=0);p/=p.mean()
                for target in ('K','q_bar'):
                    y=np.asarray(truth[tid][target])[mask];y=y/y.mean()
                    exact={'pcc':np.corrcoef(p,y)[0,1],'spearman':spearmanr(p,y).statistic,'rmse':np.sqrt(np.mean((p-y)**2))}
                    row=saved.loc[(arm,weighting,tid,target)]
                    max_error=max(max_error,max(abs(exact[k]-row[k]) for k in exact))
            # Actual expected counts after mean-one occupancy conversion in ambiguity C.
            scores=json.loads((dest/'ambiguity_codon_scores.json').read_text())
            qbar=r['q'].mean(0)[mask];q=qbar/qbar.mean()
            u=np.exp(.15*np.array([scores[cod] for cod in r['codons']])[mask]);a=(q*u).mean()
            qp=q*u/a;cp=a*c/u
            max_mean_residual=max(max_mean_residual,float(np.max(abs(20*qbar.mean()*qp*cp-20*qbar*c))))
    assert max_error<2e-6
    assert max_mean_residual<1e-12
    a=pd.read_parquet(dest/'ambiguity_per_transcript.parquet')
    assert len(a)==1920 and (a.capture_prime_min>0).all() and (a.excluded_positions==0).all()
    assert a.product_max_relative.max()<1e-12 and a.pair_ratio_max_relative.max()<1e-12
    generation=json.loads((out/'controls_data/manifest.json').read_text())
    assert digest(out/'controls_data/unbiased_counts.parquet')==generation['count_sha256']
    audit=pd.read_parquet(out/'controls_data/generation_audit.parquet')
    assert len(audit)==19204*16*2 and audit.seed.nunique()==len(audit)
    np.testing.assert_allclose(audit.original_expected_total,audit.new_expected_total,rtol=1e-12,atol=1e-12)
    # One actual bootstrap column is independently indexed with the stored draws.
    frame=pd.read_parquet(dest/'oracle_paired_per_transcript.parquet')
    part=frame.query("arm=='predicted_gamma_equal' and weights=='uniform' and target=='K' and baseline=='matched_unity'").sort_values('transcript_id')
    samples=part.pcc.to_numpy()[np.load(dest/'bootstrap_indices.npy')]
    lo,hi=np.quantile(np.median(samples,axis=1),[.025,.975]);got=paired_interval(part.pcc.to_numpy())
    np.testing.assert_array_equal([lo,hi],got[1:3])
    control_checks={}
    evaluated=out/'control_per_transcript.parquet'
    if evaluated.exists():
        reported=pd.read_parquet(evaluated).set_index(['control','transcript_id','target'])
        for kind in ('supervised_K','unbiased_counts'):
            folder=out/'controls'/kind;summary=folder/'training_summary.json'
            if not summary.is_file():continue
            state=json.loads(summary.read_text())
            assert not state['test_truth_used_for_selection']
            assert digest(folder/'predictions.parquet')==state['prediction_sha256']
            predictions=pq.read_table(folder/'predictions.parquet',filters=[('fold','=','test'),('transcript_id','in',ids)]).to_pylist()
            assert len(predictions)==len(ids)
            maximum=0.
            for r in predictions:
                tid=r['transcript_id'];x=np.asarray(r['L'],float)[5:-6];assert (x>0).all()
                x=x/x.mean()
                for target in ('K','q_bar'):
                    y=np.asarray(truth[tid][target],float)[5:-6];y=y/y.mean()
                    exact=dict(pcc=np.corrcoef(x,y)[0,1],spearman=spearmanr(x,y).statistic,rmse=np.sqrt(np.mean((x-y)**2)))
                    row=reported.loc[(kind,tid,target)]
                    maximum=max(maximum,max(abs(exact[k]-row[k]) for k in exact))
            assert maximum<1e-9
            control_checks[kind]=dict(genes=len(ids),maximum_metric_difference=float(maximum),passed=True)
    result=dict(passed=True,independent_genes_per_arm=10,independent_oracle_metric_max_difference=float(max_error),
        ambiguity_expected_count_max_difference=max_mean_residual,unbiased_count_rows=len(audit),
        count_rng_addresses_unique=True,previous_artifacts_unchanged=True,completed_control_checks=control_checks,
        note='Numerical float64 verification, not proof of identifiability or kinetic inversion')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':print(json.dumps(verify(),indent=2))
