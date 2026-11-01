#!/usr/bin/env python3
"""Matched test-set K/H recovery and count reconstruction for capture fits."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'1')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_synthetic_capture_experiments import depth_name, file_hash, read_json, verify_prepared, write_json
from analyses.analyze_synthetic_capture_pooling import normalize_nonnegative, score
from analyses.analyze_synthetic_correction_interventions import nb2_nll
from analyses.analyze_synthetic_controlled_studies import _cluster_median_ci

METRICS=('pearson','spearman','rmse','log_rmse','false_peak_fraction','peak_recall')


def profile_scores(values,target):
    return score(values,target,rankdata(target,method='average'),target>np.quantile(target,.9),
                 positive=bool(np.isfinite(values).all() and np.all(values>0)))


def bootstrap(values,genes,draws,seed):
    finite=np.isfinite(values);a=values[finite];g=np.asarray(genes)[finite]
    if not len(a):return float('nan'),float('nan'),float('nan'),0
    if len(set(g))!=len(g):return _cluster_median_ci(values,list(genes),draws=draws,seed=seed)
    rng=np.random.default_rng(seed);samples=[]
    for start in range(0,draws,256):
        ix=rng.integers(0,len(a),size=(min(256,draws-start),len(a)))
        samples.extend(np.median(a[ix],axis=1).tolist())
    return float(np.median(a)),float(np.quantile(samples,.025)),float(np.quantile(samples,.975)),len(a)


def analyze(root,output,*,allow_partial=False,draws=2000,seed=42,smoke_check=False,audit_only=False):
    plan=read_json(root/'experiment_manifest.json')
    if plan['smoke_only'] and not smoke_check:raise ValueError('Smoke artifacts cannot support scientific results')
    if draws<20:raise ValueError('Use at least twenty bootstrap draws, and 2000 for reported analyses')
    statuses={};incomplete=[]
    for t in plan['tasks']:
        path=Path(t['root'])/'execution_status.json'
        state=read_json(path) if path.exists() else {}
        statuses[t['task_id']]=state
        if state.get('status')!='complete':incomplete.append(t['task_id'])
    overview={'tasks':len(plan['tasks']),'complete':len(plan['tasks'])-len(incomplete),'incomplete':incomplete}
    print(json.dumps(overview,indent=2))
    if audit_only:return overview
    if incomplete and not allow_partial:raise ValueError('Fits are incomplete; --allow-partial explicitly analyzes complete pairs only')
    if output.exists():raise FileExistsError('Choose a new analysis output directory')
    verify_prepared(root)
    task_map={}
    for t in plan['tasks']:task_map.setdefault((t['panel'],t['depth']),{})[t['arm']]=t
    groups={key:arms for key,arms in task_map.items()
            if {'full_normalized','gamma_unity'}.issubset(arms) and
               all(statuses[t['task_id']].get('status')=='complete' for t in arms.values())}
    if not groups:raise ValueError('No complete matched model pair')
    test_ids=read_json(root/'transcript_split_manifest.json')['common_test_ids']
    inputs={str(root/'experiment_manifest.json'):file_hash(root/'experiment_manifest.json')}
    rows=[];count_rows=[]
    for (panel,depth),arms in groups.items():
        oracle_path=root/'oracles'/f'{panel}.parquet';inputs[str(oracle_path)]=file_hash(oracle_path)
        oracle={r['transcript_id']:r for r in pq.read_table(oracle_path).to_pylist()}
        if set(oracle)!=set(test_ids):raise ValueError('Oracle IDs differ from saved test IDs')
        names=plan['panels'][panel];dataset_ids=[plan['encoding'][n] for n in names]
        raw={}
        for name in names:
            path=root/'data'/depth_name(depth)/f'{name}.parquet';inputs[str(path)]=file_hash(path)
            selected={}
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128,columns=['id','ribo_cds_replicas'],use_threads=False):
                for r in batch.to_pylist():
                    if r['id'] in oracle:
                        if r['id'] in selected:raise ValueError('Duplicate count ID')
                        selected[r['id']]=np.asarray(r['ribo_cds_replicas'],dtype=float)
            if set(selected)!=set(test_ids):raise ValueError('Raw test counts are incomplete')
            raw[name]=selected
        predictions={}
        for arm,t in arms.items():
            state=statuses[t['task_id']]
            if state.get('experiment_manifest_sha256')!=inputs[str(root/'experiment_manifest.json')]:raise ValueError('Prediction belongs to another experiment plan')
            for path,h in state['output_sha256'].items():
                if file_hash(Path(path))!=h:raise ValueError('Completed model output changed')
                inputs[path]=h
            path=Path(state['test_count_predictions']);inputs[str(path)]=file_hash(path)
            required=['transcript_id','dataset_id','length','mask','codon_ids','L_bio','normalized_shape','gamma']
            result={}
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=required,use_threads=False):
                for r in batch.to_pylist():
                    tid,d=r['transcript_id'],int(r['dataset_id'])
                    if tid not in oracle or d not in dataset_ids or d in result.get(tid,{}):raise ValueError('Unexpected prediction ID')
                    n=len(oracle[tid]['K'])
                    if r['length']!=n or r['mask']!=[True]*n or r['codon_ids']!=oracle[tid]['codon_ids']:raise ValueError('Prediction/oracle support mismatch')
                    for key in ('L_bio','normalized_shape','gamma'):
                        v=np.asarray(r[key],dtype=float)
                        if v.shape!=(n,) or not np.isfinite(v).all() or np.any(v<=0):raise ValueError('Invalid predicted shape')
                    if abs(np.mean(r['L_bio'])-1)>2e-4:raise ValueError('L is not mean-one')
                    if arm!='full_original' and abs(np.mean(r['normalized_shape'])-1)>2e-4:raise ValueError('Final shape is not mean-one')
                    if arm=='gamma_unity' and not np.array_equal(r['gamma'],np.ones(n)):raise ValueError('gamma=1 test intervention failed')
                    result.setdefault(tid,{})[d]=r
            if set(result)!=set(test_ids) or any(set(v)!=set(dataset_ids) for v in result.values()):raise ValueError('Incomplete test dataset panel')
            predictions[arm]=result
        for tid in test_ids:
            o=oracle[tid];K=np.asarray(o['K']);H=np.asarray(o['H']);expected=np.asarray(o['expected_shapes'])
            counts=np.stack([raw[name][tid] for name in names])
            if counts.shape!=(len(names),2,len(K)):raise ValueError('Count/oracle shapes differ')
            means=counts.mean(1)
            smooth=counts.sum(1)+.5
            geometric=np.exp(np.log(smooth).mean(0));geometric=normalize_nonnegative(geometric)
            profiles={'arithmetic_expected':expected.mean(0),'geometric_expected':H,
                'arithmetic_counts':normalize_nonnegative(means.mean(0)),
                'geometric_counts_plus_0p5':geometric,
                'median_counts':normalize_nonnegative(np.median(means,axis=0))}
            for arm in predictions:
                profile=np.asarray(predictions[arm][tid][dataset_ids[0]]['L_bio'])
                if any(not np.allclose(r['L_bio'],profile,atol=1e-6,rtol=1e-6) for r in predictions[arm][tid].values()):
                    raise ValueError('Shared profile depends on prediction row')
                profiles[arm]=profile
                nll=[];gamma_errors=[]
                for i,d in enumerate(dataset_ids):
                    r=predictions[arm][tid][d];shape=np.asarray(r['normalized_shape'])
                    for replica in counts[i]:
                        # Working NLL conditions on the observed per-replica mean,
                        # exactly as the training pipeline; no independent depth inference.
                        nll.append(nb2_nll(replica,max(float(replica.mean()),1e-8)*shape,plan['alpha']))
                    oracle_g=np.log(expected[i])-np.log(H);oracle_g-=oracle_g.mean()
                    gamma_errors.extend((np.log(r['gamma'])-oracle_g)**2)
                count_rows.append({'panel':panel,'depth':depth,'arm':arm,'transcript_id':tid,'gene_id':o['gene_id'],
                    'count_nb_nll_raw':float(np.mean(nll)),
                    'gamma_log_rmse_to_reference':float(np.sqrt(np.mean(gamma_errors)))})
            for method,x in profiles.items():
                for target,y in [('K',K),('H',H)]:
                    rows.append({'panel':panel,'depth':depth,'method':method,'target':target,
                        'transcript_id':tid,'gene_id':o['gene_id'],**profile_scores(x,y)})
        print(f'Analyzed {panel}, depth {depth}: {len(test_ids)} matched test transcripts',flush=True)
    df=pd.DataFrame(rows);counts_df=pd.DataFrame(count_rows);summary=[];contrasts=[]
    for keys,g in df.groupby(['panel','depth','method','target'],sort=False):
        row=dict(zip(['panel','depth','method','target'],keys))
        for metric in METRICS:
            a=g[metric].to_numpy();finite=a[np.isfinite(a)]
            row.update({f'{metric}_median':float(np.median(finite)) if len(finite) else float('nan'),
                f'{metric}_q25':float(np.quantile(finite,.25)) if len(finite) else float('nan'),
                f'{metric}_q75':float(np.quantile(finite,.75)) if len(finite) else float('nan'),f'{metric}_n_valid':len(finite)})
        summary.append(row)
    comparators=['gamma_unity','arithmetic_counts','geometric_counts_plus_0p5','median_counts','arithmetic_expected','geometric_expected']
    for (panel,depth),arms in groups.items():
        for target in ('K','H'):
            group=df[(df.panel==panel)&(df.depth==depth)&(df.target==target)]
            full=group[group.method=='full_normalized'].set_index('transcript_id').loc[test_ids]
            for comparator in comparators:
                base=group[group.method==comparator].set_index('transcript_id').loc[test_ids]
                if not np.array_equal(full.gene_id,base.gene_id):raise ValueError('Paired genes differ')
                for metric in METRICS:
                    delta=full[metric].to_numpy()-base[metric].to_numpy()
                    median,low,high,n=bootstrap(delta,full.gene_id.to_numpy(),draws,seed)
                    finite=delta[np.isfinite(delta)];higher=metric in ('pearson','spearman','peak_recall')
                    contrasts.append({'panel':panel,'depth':depth,'target':target,'comparator':comparator,'metric':metric,
                        'difference':'full_normalized minus comparator','better_direction':'positive' if higher else 'negative',
                        'median_paired_difference':median,'ci95_low':low,'ci95_high':high,'n_valid':n,
                        'fraction_full_better':float(np.mean(finite>1e-12 if higher else finite<-1e-12)) if n else float('nan')})
        c=counts_df[(counts_df.panel==panel)&(counts_df.depth==depth)]
        a=c[c.arm=='full_normalized'].set_index('transcript_id').loc[test_ids]
        b=c[c.arm=='gamma_unity'].set_index('transcript_id').loc[test_ids]
        for metric in ('count_nb_nll_raw','gamma_log_rmse_to_reference'):
            v=a[metric].to_numpy()-b[metric].to_numpy();med,lo,hi,n=bootstrap(v,a.gene_id.to_numpy(),draws,seed)
            contrasts.append({'panel':panel,'depth':depth,'target':'count/referenced correction','comparator':'gamma_unity',
                'metric':metric,'difference':'full_normalized minus comparator','better_direction':'negative',
                'median_paired_difference':med,'ci95_low':lo,'ci95_high':hi,'n_valid':n,'fraction_full_better':float(np.mean(v<-1e-12))})
    count_summary=counts_df.groupby(['panel','depth','arm'])[['count_nb_nll_raw','gamma_log_rmse_to_reference']].median().reset_index()
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-',dir=output.parent) as temp:
        stage=Path(temp)
        df.to_parquet(stage/'per_transcript.parquet',index=False)
        counts_df.to_parquet(stage/'count_and_correction_metrics.parquet',index=False)
        pd.DataFrame(summary).to_csv(stage/'summary.csv',index=False)
        pd.DataFrame(contrasts).to_csv(stage/'paired_contrasts.csv',index=False)
        count_summary.to_csv(stage/'count_summary.csv',index=False)
        render_plot(df,list(groups),stage/'K_recovery.png')
        write_json(stage/'analysis_manifest.json',{'study_id':plan['study_id'],'created_at':datetime.now(timezone.utc).isoformat(),
            'source_root':str(root),'smoke_only':plan['smoke_only'],'complete_groups':len(groups),'expected_groups':len(task_map),
            'test_transcripts':len(test_ids),'bootstrap_draws':draws,'bootstrap_seed':seed,
            'uncertainty':'Whole-gene bootstrap, conditional on the fitted models and saved counts; no training-seed variability.',
            'support':plan['support'],'selection_metric':plan['selection_metric'],
            'geometric_smoothing':'Add 0.5 to each library sum of two count replicas, then normalize the geometric mean.',
            'undefined_metrics':'Keep NaN and report valid counts; centered-log errors omitted for zero-containing raw aggregates.',
            'count_nll':'Working raw NB2 likelihood conditional on the observed mean of each replica.',
            'input_sha256':inputs,'analysis_code_sha256':{str(p.relative_to(ROOT)):file_hash(p) for p in [Path(__file__),
                ROOT/'run_synthetic_capture_experiments.py',ROOT/'analyses/analyze_synthetic_capture_pooling.py',
                ROOT/'analyses/analyze_synthetic_correction_interventions.py',ROOT/'analyses/analyze_synthetic_controlled_studies.py']},
            'output_sha256':{str(p.relative_to(stage)):file_hash(p) for p in stage.iterdir() if p.is_file()}})
        stage.rename(output)
    print(f'Analysis outputs: {output}');return overview


def render_plot(df,groups,path):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/ribounmix_capture_experiment_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=list(dict.fromkeys(p for p,d in groups))
    methods=['full_normalized','gamma_unity','arithmetic_counts','geometric_counts_plus_0p5']
    labels=['Full RiboUnmix','Gamma = 1','Arithmetic counts','Geometric counts (+0.5)']
    fig,axes=plt.subplots(len(panels),3,figsize=(13,3.2*len(panels)),squeeze=False,constrained_layout=True)
    for row,panel in enumerate(panels):
        for col,metric in enumerate(('spearman','rmse','false_peak_fraction')):
            ax=axes[row,col]
            for method,label in zip(methods,labels,strict=True):
                g=df[(df.panel==panel)&(df.target=='K')&(df.method==method)]
                med=g.groupby('depth')[metric].median().sort_index()
                ax.plot(med.index,med.values,'o-',label=label)
            ax.set_xscale('log');ax.set_xlabel('Reads/codon per library replica');ax.set_ylabel(metric.replace('_',' '))
            ax.set_title(panel.replace('proposal','').replace('_',' '));ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Known K recovery on identical held-out transcripts')
    for suffix in ('png','pdf','svg'):fig.savefig(path.with_suffix('.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-dir',type=Path)
    p.add_argument('--allow-partial',action='store_true');p.add_argument('--audit-only',action='store_true')
    p.add_argument('--bootstrap-draws',type=int,default=2000);p.add_argument('--bootstrap-seed',type=int,default=42)
    p.add_argument('--smoke-check',action='store_true',help='Explicitly label results from CPU fixture predictions as smoke-only')
    args=p.parse_args()
    if not args.audit_only and args.output_dir is None:p.error('--output-dir is required for analysis')
    analyze(args.source_root.expanduser().resolve(),args.output_dir.expanduser().resolve() if args.output_dir else None,
        allow_partial=args.allow_partial,draws=args.bootstrap_draws,seed=args.bootstrap_seed,
        smoke_check=args.smoke_check,audit_only=args.audit_only)


if __name__=='__main__':main()
