#!/usr/bin/env python3
"""Targeted frozen-prediction feasibility diagnostics, not a new broad sweep."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata
from analyses.ribounmix_v2_feasibility_common import context,oracle_rows,frozen_predictions,verify_reuse,digest,normalize
from analyses.analyze_ribounmix_v2_offline_diagnostics import paired_interval
from run_synthetic_tasep_capture_bias import generating_means

METRICS=('pcc','spearman','rmse')
ARMS=('predicted_gamma_equal','predicted_gamma_score')

def write_json(path:Path,value:dict) -> None:
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def metric_matrix(pred:np.ndarray,target:np.ndarray) -> dict[str,np.ndarray]:
    """Exact established definitions, vectorized; undefined correlations stay NaN."""
    x=np.atleast_2d(np.asarray(pred,np.float64));x=x/x.mean(1,keepdims=True)
    y=normalize(target)
    def corr(a,b):
        a=a-a.mean(1,keepdims=True);b=b-b.mean()
        denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b)
        with np.errstate(divide='ignore',invalid='ignore'):
            return np.clip(np.sum(a*b,axis=1)/denom,-1,1)
    return dict(pcc=corr(x,y),spearman=corr(rankdata(x,axis=1),rankdata(y)),
                rmse=np.sqrt(np.mean((x-y)**2,axis=1)))

def aggregate_summary(df:pd.DataFrame,keys:list[str],columns:list[str]) -> pd.DataFrame:
    rows=[]
    for key,part in df.groupby(keys,dropna=False,sort=True):
        tag=dict(zip(keys,key if isinstance(key,tuple) else (key,),strict=True))
        for column in columns:
            x=part[column].to_numpy(float);valid=np.isfinite(x)
            rows.append({**tag,'metric':column,'median':float(np.median(x[valid])) if valid.any() else np.nan,
                'mean':float(np.mean(x[valid])) if valid.any() else np.nan,'n_valid':int(valid.sum()),'n_undefined':int((~valid).sum())})
    return pd.DataFrame(rows)

def paired_summary(df:pd.DataFrame,keys:list[str],columns:list[str]) -> pd.DataFrame:
    rows=[]
    for key,part in df.groupby(keys,dropna=False,sort=True):
        tag=dict(zip(keys,key if isinstance(key,tuple) else (key,),strict=True))
        part=part.sort_values('transcript_id');assert part.transcript_id.is_unique
        for col in columns:
            point,lo,hi,n=paired_interval(part[col].to_numpy(float),1000)
            rows.append({**tag,'metric':col,'median_paired_difference':point,'ci_low':lo,'ci_high':hi,
                         'n_valid':n,'n_undefined':len(part)-n})
    return pd.DataFrame(rows)

def offline(ctx:dict,out:Path) -> None:
    dest=out/'offline';dest.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    authenticated=verify_reuse(ctx);prior=ROOT/ctx['cfg']['offline']
    old=pd.read_parquet(prior/'per_transcript_recovery.parquet')
    old=old[(old.panel=='all_sixteen')|(old.source=='biology')].copy()
    # Reuse every previous readout metric, including exact historical tie handling.
    old.to_parquet(dest/'reused_per_transcript.parquet',index=False)
    pd.read_csv(prior/'recovery_summary.csv').query("panel == 'all_sixteen' or source == 'biology'").to_csv(dest/'reused_summary.csv',index=False)
    truth={r['transcript_id']:r for r in pq.read_table(ctx['snapshot']/'evaluation_truth.parquet').to_pylist()}
    ids=sorted(truth);assert len(ids)==1920 and len({r['gene_id'] for r in truth.values()})==1920
    pd.DataFrame({'transcript_id':ids,'gene_id':[truth[t]['gene_id'] for t in ids]}).to_csv(dest/'bootstrap_gene_order.csv',index=False)
    # Store the actual common resample array; previous reports regenerated it.
    np.save(dest/'bootstrap_indices.npy',np.random.default_rng(42).integers(len(ids),size=(1000,len(ids))))
    weights={'uniform':np.ones(16)/16,'score':np.array([ctx['tasks']['predicted_gamma_score']['score_weights'][n] for n in ctx['names']])}
    write_json(dest/'weights.json',{k:dict(zip(ctx['names'],v.tolist())) for k,v in weights.items()})
    rows={r['transcript_id']:r for r in oracle_rows(ctx,set(ids))}
    checks=[];ambiguity=[];oracle=[];amplification=[]
    rng=np.random.default_rng(ctx['cfg']['ambiguity_seed'])
    codons=sorted({c for r in rows.values() for c in r['codons']})
    scores=dict(zip(codons,rng.uniform(-1,1,len(codons))))
    write_json(dest/'ambiguity_codon_scores.json',scores)
    for tid in ids:
        r=rows[tid];m=r['mask'];qbar=r['q'].mean(0)[m];c=r['capture'][:,m]
        assert np.array_equal(qbar,np.asarray(truth[tid]['q_bar'])[m])
        r['qbar']=qbar;r['c']=c
        lam=np.stack([generating_means(r['q'],v,20,[1,1]).mean(0)[m] for v in r['capture']])
        r['lam']=lam
        check=dict(transcript_id=tid,lambda_identity_abs=float(np.max(abs(lam-20*qbar*c))),
                   capture_min=float(c.min()),capture_max=float(c.max()),qbar_min=float(qbar.min()))
        for wname,w in weights.items():
            star=normalize(w@(lam/c));check['oracle_star_'+wname+'_max_abs']=float(np.max(abs(star-normalize(qbar))))
            for target in ('K','q_bar'):
                metrics=metric_matrix(star,np.asarray(truth[tid][target])[m])
                oracle.append(dict(arm='noiseless',weights=wname,transcript_id=tid,gene_id=truth[tid]['gene_id'],target=target,
                                   **{k:float(v[0]) for k,v in metrics.items()}))
        checks.append(check)
        q=normalize(qbar);u=np.exp(ctx['cfg']['ambiguity_log_strength']*np.array([scores[cod] for cod in r['codons']])[m])
        a=np.mean(q*u);qp=q*u/a;cp=a*c/u
        pair_residual=np.max(abs((cp/cp[0])/(c/c[0])-1))
        ambiguity.append(dict(transcript_id=tid,gene_id=truth[tid]['gene_id'],
            occupancy_rmse=float(np.sqrt(np.mean((qp-q)**2))),occupancy_max_relative=float(np.max(abs(qp/q-1))),
            occupancy_pcc=float(metric_matrix(qp,q)['pcc'][0]),qprime_mean=float(qp.mean()),
            product_max_absolute=float(np.max(abs(qp*cp-q*c))),
            product_max_relative=float(np.max(abs(qp*cp/(q*c)-1))),pair_ratio_max_relative=float(pair_residual),
            u_min=float(u.min()),u_max=float(u.max()),capture_prime_min=float(cp.min()),capture_prime_max=float(cp.max()),
            probability_violations=int((cp>1).sum()),positions=int(c.size),excluded_positions=0))
        if tid==ids[0]:np.savez_compressed(dest/'ambiguity_example.npz',q=q,qprime=qp,u=u,capture=c,capture_prime=cp)
    checkframe=pd.DataFrame(checks);checkframe.to_csv(dest/'mean_identity_checks.csv',index=False)
    assert checkframe.lambda_identity_abs.max()<1e-12
    assert max(checkframe['oracle_star_uniform_max_abs'].max(),checkframe['oracle_star_score_max_abs'].max())<1e-12
    pd.DataFrame(ambiguity).to_parquet(dest/'ambiguity_per_transcript.parquet',index=False)
    old_index=old.set_index(['source','arm','weighting','readout','target','transcript_id'])
    sensitivity_writer=None;max_split=0.;max_shape_scale=0.;buffer=[]
    for arm in ARMS:
        native='score' if arm.endswith('score') else 'uniform';v=weights[native]
        print('Frozen diagnostics',arm,flush=True)
        for k,(tid,L,mu) in enumerate(frozen_predictions(ctx,arm)):
            r=rows[tid];mask=r['mask'];c,lam=r['c'],r['lam'];gene=truth[tid]['gene_id']
            for wname,w in weights.items():
                # Unity included as a deliberately misspecified oracle baseline, separately labeled.
                estimate=normalize(w@(mu/c))
                for target in ('K','q_bar'):
                    metrics=metric_matrix(estimate,np.asarray(truth[tid][target])[mask])
                    oracle.append(dict(arm=arm,weights=wname,transcript_id=tid,gene_id=gene,target=target,
                                       **{name:float(value[0]) for name,value in metrics.items()}))
            if arm!='predicted_unity':
                e=mu-lam;bins=ctx['cfg']['capture_bins']
                for low,high in zip(bins[:-1],bins[1:]):
                    support=(c>low)&(c<=high);n=int(support.sum())
                    amplification.append(dict(arm=arm,transcript_id=tid,lower=low,upper=high,n_positions=n,
                        raw_error_mse=float(np.mean(e[support]**2)) if n else np.nan,
                        corrected_error_mse=float(np.mean((e/c)[support]**2)) if n else np.nan,
                        corrected_sse=float(np.sum((e/c)[support]**2)),raw_sse=float(np.sum(e[support]**2)),
                        squared_inverse_capture_mean=float(np.mean(1/c[support]**2)) if n else np.nan))
            h=mu/mu.mean(1,keepdims=True);raw=v@mu;shape=v@h
            profiles=[];labels=[]
            for j,name in enumerate(ctx['names']):
                for intervention,factor in [('scale',.1),('scale',1.),('scale',10.),('leave_one_out',0.),('duplicate',2.),('split_weight',1.)]:
                    w=v.copy()
                    if intervention=='leave_one_out':w[j]=0.;w/=w.sum()
                    if intervention=='duplicate':w[j]*=2;w/=w.sum()
                    if intervention=='scale':
                        raw_new=normalize(raw+(factor-1)*v[j]*mu[j])
                        # Evaluate normalized-shape invariance through actual scaled arrays.
                        scaled=mu[j]*factor;hj=scaled/scaled.mean()
                        shape_new=normalize(shape+v[j]*(hj-h[j]))
                        max_shape_scale=max(max_shape_scale,float(np.max(abs(shape_new-normalize(shape)))))
                    elif intervention=='split_weight':
                        xx=np.concatenate((mu,mu[j:j+1]));ww=np.r_[v,v[j]/2];ww[j]/=2
                        raw_new=normalize(ww@xx)
                        shape_new=normalize(ww@(xx/xx.mean(1,keepdims=True)))
                        max_split=max(max_split,float(np.max(abs(raw_new-normalize(raw)))),float(np.max(abs(shape_new-normalize(shape)))))
                    else:raw_new=normalize(w@mu);shape_new=normalize(w@h)
                    for readout,profile,baseline in [('A_raw',raw_new,normalize(raw)),('A_shape',shape_new,normalize(shape))]:
                        labels.append(dict(arm=arm,weights=native,transcript_id=tid,gene_id=gene,dataset=name,
                            intervention=intervention,factor=factor,readout=readout,
                            output_change_rmse=float(np.sqrt(np.mean((profile-baseline)**2))),
                            output_change_max=float(np.max(abs(profile-baseline)))))
                        profiles.append(profile)
            matrix=np.stack(profiles)
            for target in ('K','q_bar'):
                metrics=metric_matrix(matrix,np.asarray(truth[tid][target])[mask])
                for j,label in enumerate(labels):
                    # Reuse saved unperturbed metrics, do not recompute prior aggregation analysis.
                    base=old_index.loc[('fitted',arm,'native',label['readout'],target,tid)]
                    for name,values in metrics.items():
                        label[target+'_'+name]=float(values[j]);label['delta_'+target+'_'+name]=float(values[j]-base[name])
            buffer.extend(labels)
            if len(buffer)>=10000:
                table=pa.Table.from_pylist(buffer)
                if sensitivity_writer is None:sensitivity_writer=pq.ParquetWriter(dest/'sensitivity_per_transcript.parquet',table.schema,compression='zstd')
                sensitivity_writer.write_table(table);buffer=[]
            if k%400==0:print(arm,k,flush=True)
    if buffer:sensitivity_writer.write_table(pa.Table.from_pylist(buffer))
    sensitivity_writer.close()
    assert max_split<1e-12 and max_shape_scale<1e-12
    write_json(dest/'sensitivity_invariants.json',dict(max_split_weight_output_abs=max_split,
        max_scalar_shape_balanced_output_abs=max_shape_scale,original_L_output_change=0.,
        original_L_K_and_qbar_metric_change=0.,scope='Frozen outputs only; no retraining or re-centering'))
    oracle=pd.DataFrame(oracle);oracle.to_parquet(dest/'oracle_per_transcript.parquet',index=False)
    aggregate_summary(oracle,['arm','weights','target'],list(METRICS)).to_csv(dest/'oracle_summary.csv',index=False)
    paired=[]
    for rec in oracle[oracle.arm.isin(ARMS)].to_dict('records'):
        for baseline,barm,bweight,readout in [('original_L',rec['arm'],'native','L'),
                   ('raw_arithmetic',rec['arm'],rec['weights'],'A_raw'),('matched_unity','predicted_unity','native','L')]:
            saved=old_index.loc[('fitted',barm,bweight,readout,rec['target'],rec['transcript_id'])]
            paired.append({k:rec[k] for k in ('arm','weights','target','transcript_id','gene_id')}|
                          {'baseline':baseline}|{m:rec[m]-saved[m] for m in METRICS})
    paired=pd.DataFrame(paired);paired.to_parquet(dest/'oracle_paired_per_transcript.parquet',index=False)
    paired_summary(paired,['arm','weights','target','baseline'],list(METRICS)).to_csv(dest/'oracle_paired_summary.csv',index=False)
    pd.DataFrame(amplification).to_parquet(dest/'capture_error_by_bin.parquet',index=False)
    sense=pd.read_parquet(dest/'sensitivity_per_transcript.parquet')
    cols=['output_change_rmse']+[f'delta_{t}_{m}' for t in ('K','q_bar') for m in METRICS]
    keys=['arm','weights','intervention','factor','readout']
    aggregate_summary(sense,keys+['dataset'],cols).to_csv(dest/'sensitivity_by_dataset.csv',index=False)
    # Dataset interventions are dependent: average them within gene before bootstrap.
    grouped=sense.groupby(keys+['transcript_id','gene_id'],as_index=False)[cols].mean()
    grouped.to_parquet(dest/'sensitivity_gene_averages.parquet',index=False)
    paired_summary(grouped,keys,cols).to_csv(dest/'sensitivity_summary.csv',index=False)
    inputs=authenticated
    for path in [ROOT/'config/experiment_designs/ribounmix_v2_cds_feasibility.yaml',Path(__file__),
                 ROOT/'analyses/ribounmix_v2_feasibility_common.py',ROOT/ctx['cfg']['capture']/'biological_references.parquet',
                 ROOT/'Utils/synthetic_capture_features.py',ROOT/'run_synthetic_tasep_capture_bias.py']:
        inputs.append(dict(path=str(path.relative_to(ROOT)),sha256=digest(path)))
    for r in inputs:assert digest(ROOT/r['path'])==r['sha256']
    write_json(dest/'provenance.json',dict(inputs=inputs,elapsed_seconds=time.monotonic()-started,
        reused_analysis=str(prior.relative_to(ROOT)),historical_files_unchanged=True,
        outputs=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in sorted(dest.iterdir()) if p.is_file()]))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['offline']);args=p.parse_args()
    ctx=context();out=ROOT/ctx['cfg']['output'];out.mkdir(parents=True,exist_ok=True);offline(ctx,out)

if __name__=='__main__':main()
