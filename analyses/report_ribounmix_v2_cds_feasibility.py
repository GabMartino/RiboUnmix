#!/usr/bin/env python3
"""Report completed frozen diagnostics; evaluate controls only after selection.

--allow-pending creates an explicitly interim report. No checkpoint or readout
is chosen here; a control must have its training_summary.json before test
evaluation. All historical metrics are read, never recomputed by this script.
"""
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
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyses.ribounmix_v2_feasibility_common import context, digest
from analyses.analyze_ribounmix_v2_offline_diagnostics import metric_values
from analyses.analyze_ribounmix_v2_cds_feasibility import aggregate_summary, paired_summary

KINDS = ('supervised_K', 'unbiased_counts')
ARMS = ('predicted_gamma_equal', 'predicted_gamma_score')
METRICS = ['pcc', 'spearman', 'rmse']

def table(frame: pd.DataFrame) -> str:
    """Small Markdown tables without an optional tabulate dependency."""
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return 'undefined' if not np.isfinite(x) else f'{x:.6f}'
        return str(x).replace('|', '/')
    return '\n'.join(['| ' + ' | '.join(map(str, frame.columns)) + ' |',
        '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
        ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None)])

def evaluate_controls(ctx: dict, out: Path) -> tuple[dict, pd.DataFrame]:
    records, states = [], {}
    old = pd.read_parquet(out/'offline/reused_per_transcript.parquet')
    truth = {r['transcript_id']: r for r in pq.read_table(ctx['snapshot']/'evaluation_truth.parquet').to_pylist()}
    for kind in KINDS:
        folder = out/'controls'/kind
        if not (folder/'training_summary.json').is_file():
            states[kind] = {'status': 'unfinished; no test evaluation'}
            continue
        state = json.loads((folder/'training_summary.json').read_text())
        assert not state['test_truth_used_for_selection']
        assert digest(folder/'predictions.parquet') == state['prediction_sha256']
        states[kind] = dict(status='completed', **state)
        rows = pq.read_table(folder/'predictions.parquet', filters=[('fold', '=', 'test')]).to_pylist()
        assert len(rows) == len(truth) and {r['transcript_id'] for r in rows} == set(truth)
        for row in rows:
            tid = row['transcript_id']; y = truth[tid]; n = len(row['L']); mask = slice(5, n-6)
            for target in ('K', 'q_bar'):
                values = metric_values(np.asarray(row['L'])[mask], np.asarray(y[target])[mask])
                records.append(dict(control=kind, transcript_id=tid, gene_id=y['gene_id'], target=target,
                                    **{m: values[m] for m in METRICS}))
    result = pd.DataFrame(records)
    if len(result):
        result.to_parquet(out/'control_per_transcript.parquet', index=False)
        aggregate_summary(result, ['control', 'target'], METRICS).to_csv(out/'control_summary.csv', index=False)
        pairs = []
        for kind in result.control.unique():
            for target in ('K', 'q_bar'):
                a = result.query('control == @kind and target == @target').set_index('transcript_id')
                for arm, readout in [('predicted_unity', 'L'), *[(arm, r) for arm in ARMS for r in ('L', 'A_raw')]]:
                    b = old.query("source == 'fitted' and arm == @arm and weighting == 'native' and readout == @readout and target == @target").set_index('transcript_id')
                    assert set(a.index) == set(b.index)
                    for tid in sorted(a.index):
                        pairs.append(dict(control=kind, target=target, baseline=arm+'/'+readout,
                            transcript_id=tid, gene_id=a.loc[tid, 'gene_id'],
                            **{m: a.loc[tid, m]-b.loc[tid, m] for m in METRICS}))
        pairs = pd.DataFrame(pairs)
        pairs.to_parquet(out/'control_paired_per_transcript.parquet', index=False)
        paired_summary(pairs, ['control', 'target', 'baseline'], METRICS).to_csv(out/'control_paired_summary.csv', index=False)
    return states, result

def summary_wide(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return frame.pivot(index=keys, columns='metric', values='median').reset_index()[keys+METRICS]

def figures(out: Path, prior: pd.DataFrame, oracle: pd.DataFrame, control: pd.DataFrame) -> None:
    figdir = out/'figures'; figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    labels, values = [], []
    for arm, readout, label in [('predicted_unity','L','Gamma = 1'),
            ('predicted_gamma_equal','L','Equal: L'),('predicted_gamma_equal','A_raw','Equal: raw'),
            ('predicted_gamma_score','L','Score: L'),('predicted_gamma_score','A_raw','Score: raw')]:
        part=prior.query("source=='fitted' and arm==@arm and weighting=='native' and readout==@readout and metric=='pcc'")
        labels.append(label);values.append([float(part.query('target==@t')['median'].iloc[0]) for t in ('K','q_bar')])
    for arm, w, label in [(ARMS[0],'uniform','Equal: oracle'),(ARMS[1],'score','Score: oracle')]:
        part=oracle.query("arm==@arm and weights==@w and metric=='pcc'")
        labels.append(label);values.append([float(part.query('target==@t')['median'].iloc[0]) for t in ('K','q_bar')])
    if len(control):
        for kind in control.control.unique():
            labels.append(kind);values.append([control.query('control==@kind and target==@t').pcc.median() for t in ('K','q_bar')])
    fig, ax=plt.subplots(figsize=(9,5)); y=np.arange(len(labels));v=np.asarray(values)
    ax.scatter(v[:,0],y,label='versus K',s=48);ax.scatter(v[:,1],y,label='versus finite q-bar',marker='s',s=38)
    ax.set(yticks=y,yticklabels=labels,xlim=(.82,1.005),xlabel='Median per-gene Pearson correlation')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.legend(loc='lower left');fig.tight_layout()
    fig.savefig(figdir/'recovery.png',dpi=160);plt.close(fig)
    s=pd.read_csv(out/'offline/sensitivity_summary.csv')
    cases=[('scale',.1,'Scale 0.1'),('scale',10.,'Scale 10'),('leave_one_out',0.,'Leave ID out'),('duplicate',2.,'Duplicate ID'),('split_weight',1.,'Split weight')]
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),sharey=True)
    for ax,arm in zip(axes,ARMS):
        for r,offset in [('A_raw',-.10),('A_shape',.10)]:
            for j,(intervention,factor,label) in enumerate(cases):
                row=s.query("arm==@arm and readout==@r and intervention==@intervention and factor==@factor and metric=='delta_K_pcc'").iloc[0]
                point=row.median_paired_difference
                ax.errorbar(point,j+offset,xerr=[[max(0,point-row.ci_low)],[max(0,row.ci_high-point)]],fmt='o',color='C0' if r=='A_raw' else 'C1',label=r if j==0 else None)
        ax.axvline(0,color='gray',lw=1);ax.set(title=arm.replace('predicted_gamma_','').title()+' reference',yticks=range(5),yticklabels=[c[2] for c in cases],xlabel='Change in K Pearson (gene bootstrap 95% CI)');ax.legend()
    axes[0].invert_yaxis();fig.tight_layout();fig.savefig(figdir/'sensitivity.png',dpi=160);plt.close(fig)
    b=pd.read_parquet(out/'offline/capture_error_by_bin.parquet').groupby(['arm','lower','upper'])[['n_positions','raw_sse','corrected_sse']].sum().reset_index()
    b['position_share']=b.n_positions/b.groupby('arm').n_positions.transform('sum')
    b['error_share']=b.corrected_sse/b.groupby('arm').corrected_sse.transform('sum')
    b['corrected_rmse']=np.sqrt(b.corrected_sse/b.n_positions)
    b.to_csv(out/'capture_error_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,arm in zip(axes,ARMS):
        z=b.query('arm==@arm');i=np.arange(len(z))
        ax.bar(i-.18,z.position_share,width=.36,label='Position share');ax.bar(i+.18,z.error_share,width=.36,label='Corrected squared-error share')
        ax.set(xticks=i,xticklabels=[f'{lo:g}–{hi:g}' for lo,hi in zip(z.lower,z.upper)],xlabel='True capture factor (oracle bins)',ylabel='Fraction',title=arm.replace('predicted_gamma_','').title());ax.tick_params(axis='x',rotation=30);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(figdir/'capture_error.png',dpi=160);plt.close(fig)
    a=pd.read_parquet(out/'offline/ambiguity_per_transcript.parquet');example=np.load(out/'offline/ambiguity_example.npz')
    fig,axes=plt.subplots(1,2,figsize=(11,4));n=min(120,len(example['q']))
    axes[0].plot(example['q'][:n],label='q');axes[0].plot(example['qprime'][:n],label='q-prime',alpha=.8)
    axes[0].set(xlabel='Interior codon index',ylabel='Mean-one occupancy',title='First gene in fixed ordering');axes[0].legend()
    axes[1].hist(a.occupancy_rmse,bins=25,color='C2');axes[1].set(xlabel='RMSE(q-prime, q)',ylabel='Genes',title='Same count means; changed occupancy')
    fig.tight_layout();fig.savefig(figdir/'ambiguity.png',dpi=160);plt.close(fig)

def report(ctx: dict, out: Path, states: dict, controls: pd.DataFrame) -> None:
    prior=pd.read_csv(out/'offline/reused_summary.csv');oracle=pd.read_csv(out/'offline/oracle_summary.csv')
    figures(out,prior,oracle,controls)
    old=prior.query("(source=='fitted' and weighting=='native') or source=='noiseless' or source=='biology'")
    old=old[old.metric.isin(METRICS)]
    reuse=summary_wide(old,['source','arm','weighting','readout','target'])
    reuse.to_csv(out/'reused_comparison_table.csv',index=False)
    oracletable=summary_wide(oracle,['arm','weights','target'])
    oracletable.to_csv(out/'oracle_comparison_table.csv',index=False)
    pair=pd.read_csv(out/'offline/oracle_paired_summary.csv')
    native=pair[((pair.arm==ARMS[0])&(pair.weights=='uniform'))|((pair.arm==ARMS[1])&(pair.weights=='score'))]
    native=native[['arm','target','baseline','metric','median_paired_difference','ci_low','ci_high','n_valid']]
    sense=pd.read_csv(out/'offline/sensitivity_summary.csv')
    st=sense[sense.metric.isin(['output_change_rmse','delta_K_pcc','delta_q_bar_pcc'])]
    st=st.pivot(index=['arm','intervention','factor','readout'],columns='metric',values='median_paired_difference').reset_index()
    st.to_csv(out/'sensitivity_comparison_table.csv',index=False)
    a=pd.read_parquet(out/'offline/ambiguity_per_transcript.parquet')
    identity=pd.read_csv(out/'offline/mean_identity_checks.csv')
    inv=json.loads((out/'offline/sensitivity_invariants.json').read_text())
    complete=all(v['status']=='completed' for v in states.values())
    controltext=[]
    for kind,state in states.items():
        if state['status']=='completed':
            controltext.append(f"- **{kind}: completed.** Selected epoch {state['selected_epoch']}; validation objective {state['selected_validation']:.8g}; timer exhausted: {state['timer_exhausted']}. No test target was used for selection.")
        else:
            path=out/'controls'/kind/'logs/control/metrics.csv'
            logs=pd.read_csv(path).dropna(subset=['val_objective']) if path.exists() else pd.DataFrame()
            msg=f"Last recorded validation: epoch {int(logs.epoch.iloc[-1])}, objective {logs.val_objective.iloc[-1]:.8g}." if len(logs) else ''
            controltext.append(f'- **{kind}: unfinished.** {msg} No test evaluation or final recovery claim is available.')
    controltable=table(summary_wide(pd.read_csv(out/'control_summary.csv'),['control','target'])) if len(controls) else 'No completed control predictions yet. Validation loss is not a held-out recovery score.'
    decisions={}
    for kind in KINDS:
        if states[kind]['status']=='completed':
            z=controls.query("control==@kind and target=='K'")
            decisions[kind]=f"Held-out medians: K PCC {z.pcc.median():.6f}, Spearman {z.spearman.median():.6f}, shape RMSE {z.rmse.median():.6f}. This is a bounded, validation-selected result for this simulator."
        else:decisions[kind]='Unresolved: training is unfinished; validation losses are not held-out recovery results.'
    template=ROOT/'analyses/ribounmix_v2_cds_feasibility_report_template.md'
    text=template.read_text()
    replacements={
        'STATUS': 'Completed numerical diagnostics and controls' if complete else 'Interim: numerical diagnostics complete; training controls unfinished',
        'UPDATED':datetime.now(timezone.utc).isoformat(),
        'REUSED_TABLE':table(reuse), 'ORACLE_TABLE':table(oracletable), 'PAIRED_TABLE':table(native),
        'SENSITIVITY_TABLE':table(st), 'CONTROL_STATUS':'\n'.join(controltext), 'CONTROL_TABLE':controltable,
        'SUPERVISED_DECISION':decisions['supervised_K'], 'COUNTS_DECISION':decisions['unbiased_counts'],
        'NEXT_DECISION':('Prioritize a fixed, stress-tested count-free-at-inference readout and an explicit restriction on the biological interpretation; interpret the completed control differences above.' if complete else 'Finish the two controls; meanwhile prioritize a fixed, stress-tested readout and an explicit restriction on the biological interpretation.'),
        'LAMBDA_RESIDUAL':f'{identity.lambda_identity_abs.max():.4g}',
        'ORACLE_RESIDUAL':f"{max(identity.oracle_star_uniform_max_abs.max(),identity.oracle_star_score_max_abs.max()):.4g}",
        'SPLIT_RESIDUAL':f"{inv['max_split_weight_output_abs']:.4g}",
        'SHAPE_RESIDUAL':f"{inv['max_scalar_shape_balanced_output_abs']:.4g}",
        'AMBIGUITY_RMSE':f'{a.occupancy_rmse.median():.6f}',
        'AMBIGUITY_PCC':f'{a.occupancy_pcc.median():.6f}',
        'AMBIGUITY_RELATIVE':f'{a.product_max_relative.max():.4g}',
        'AMBIGUITY_RATIO':f'{a.pair_ratio_max_relative.max():.4g}',
        'CAPTURE_MAX':f'{a.capture_prime_max.max():.6f}',
        'VIOLATING_GENES':str(int((a.probability_violations>0).sum())),
        'VIOLATING_POSITIONS':str(int(a.probability_violations.sum())),
        'POSITIVE_CAPTURE_MIN':f'{a.capture_prime_min.min():.6g}',
    }
    for key,value in replacements.items():text=text.replace('{{'+key+'}}',value)
    assert '{{' not in text
    (out/'report.md').write_text(text)
    (out/'control_status.json').write_text(json.dumps(states,indent=2)+'\n')

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-pending',action='store_true')
    args=parser.parse_args();started=time.monotonic();ctx=context();out=ROOT/ctx['cfg']['output']
    if not args.allow_pending:
        assert all((out/'controls'/k/'training_summary.json').exists() for k in KINDS),'Controls unfinished: use --allow-pending for an explicitly interim report'
    states,controls=evaluate_controls(ctx,out);report(ctx,out,states,controls)
    # This manifest authenticates the reporting stage. Input/run manifests remain separate.
    # Live heartbeat/lock files are operational state, not immutable evidence.
    artifacts=[p for p in out.iterdir() if p.is_file() and p.name!='reporting_manifest.json'
               and not p.name.startswith('supervisor')]+list((out/'figures').glob('*.png'))
    inputs=[ROOT/'config/experiment_designs/ribounmix_v2_cds_feasibility.yaml',
            ROOT/'analyses/run_ribounmix_v2_feasibility_controls.py',
            ROOT/'analyses/ribounmix_v2_feasibility_common.py',Path(__file__),
            ROOT/'analyses/ribounmix_v2_cds_feasibility_report_template.md',
            ROOT/'Models/RiboUnmixv2Model/RiboUnmixv2Model.py',
            ROOT/'Models/RiboUnmixv2LightningModule.py',
            ROOT/'Models/RiboUnmixModel/SharedProfileModel.py',
            out/'controls_data/manifest.json',out/'controls_data/unbiased_counts.parquet']
    for kind in KINDS:
        folder=out/'controls'/kind
        if (folder/'config.yaml').exists():inputs.append(folder/'config.yaml')
        if states[kind]['status']=='completed':
            artifacts.extend([folder/'predictions.parquet',folder/'training_summary.json'])
    manifest=dict(schema_version=1,claim_id='CDS_ONLY_K_FEASIBILITY_20261013',
        repository=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),dirty=True),
        command=' '.join(sys.argv),environment=dict(software=[platform.python_version()]+[f'{n} {importlib.metadata.version(n)}' for n in ('numpy','scipy','pandas','torch','lightning','pyarrow')],hardware='Local RTX 3070 Laptop 8 GiB for controls; CPU float64 diagnostics'),
        mathematics=dict(assertion_tested='Finite all16 depth20 K recovery, oracle correction, frozen-output sensitivity and occupancy/capture ambiguity; completed controls only',
            coefficient_domain='Float64 numerical diagnostics; float32/BF16 neural training',
            conventions='Interior [5:n-6], positive mean-one shapes, 1920 test genes, paired gene medians',
            inputs=[ctx['cfg']['snapshot'],str(out/'offline/provenance.json'),str(Path(__file__).relative_to(ROOT))],
            bounds=dict(test_genes=1920,datasets=16,depth=20,training_seeds=[42],bootstrap_draws=1000),
            non_claims=['Not universal K identifiability','Not validated kinetic inversion','Not independent post-selection validation','Unfinished controls have no test result']),
        randomness=dict(used=True,generator='PCG64 bootstrap and ambiguity; torch control training',seed=42),
        run=dict(started_at=datetime.now(timezone.utc).isoformat(),runtime_seconds=time.monotonic()-started,exit_status=0),
        outputs=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in artifacts],
        current_input_snapshot=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in inputs],
        checks=[json.loads((out/'verification.json').read_text())],result='Report generated; see explicit control status',
        residual_risks=['Original RiboArt K generator source unavailable','Single simulator realization and seed','Version-1 manifest does not enforce resource limits; detailed numerical input hashes are in offline/provenance.json','Resumed controls do not restore the exact dropout RNG stream','Control source hashes are a report-time snapshot, not an immutable prelaunch capture; continuation/logging code changed after initial launch'])
    (out/'reporting_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(out/'report.md',flush=True)

if __name__=='__main__':main()
