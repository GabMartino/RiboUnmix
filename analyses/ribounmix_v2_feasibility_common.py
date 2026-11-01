"""Shared, explicitly oracle-only data access for the CDS feasibility diagnostics."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterator
import numpy as np
import pyarrow.parquet as pq
import yaml
from analyses.analyze_ribounmix_v2_offline_diagnostics import digest, normalize, prediction_groups
from Utils.synthetic_capture_features import fragment_features, capture_effects

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'config/experiment_designs/ribounmix_v2_cds_feasibility.yaml'

def settings() -> dict:
    return yaml.safe_load(DESIGN.read_text())

def context() -> dict:
    cfg = settings()
    snap = ROOT / cfg['snapshot']
    manifest = json.loads((snap / 'experiment_manifest.json').read_text())
    tasks = {t['arm']: t for t in manifest['tasks'] if t['panel'] == 'all_sixteen' and t['depth'] == 20}
    names = tasks['predicted_unity']['datasets']
    return dict(cfg=cfg, snapshot=snap, tasks=tasks, names=names,
                encoding=yaml.safe_load((snap/'dataset_encoding.yaml').read_text()),
                folds=json.loads((snap/'folds.json').read_text()),
                capture_design=yaml.safe_load((snap/'capture_design.yaml').read_text()),
                coefficients=json.loads((snap/'capture_coefficients.json').read_text()))

def oracle_rows(ctx: dict, ids: set[str]) -> Iterator[dict]:
    """Yield saved q and exact capture; NEVER call from model forward/loss."""
    seq = {r['transcript_id']: r['codons'] for r in pq.read_table(
        ctx['snapshot']/'sequences.parquet', columns=['transcript_id','codons']).to_pylist()
        if r['transcript_id'] in ids}
    path = ROOT / ctx['cfg']['capture'] / 'biological_references.parquet'
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            tid = row['transcript_id']
            if tid not in ids:
                continue
            codons = seq[tid]
            n = len(codons)
            mask = np.zeros(n, bool); mask[5:n-6] = True
            q = np.array([row['q_rep1'],row['q_rep2']], dtype=np.float64)
            assert q.shape == (2,n) and np.array_equal(mask,row['complete_fragment_mask'])
            f = fragment_features(codons,ctx['capture_design'])
            values = {}
            for m in ctx['capture_design']['mechanisms']:
                c,_ = capture_effects(f,m,ctx['capture_design'],ctx['coefficients'])
                for j,lib in enumerate(ctx['capture_design']['libraries']):
                    values[f"artificial_tasep_{m['name']}_{lib['name']}"] = c[j]
            capture = np.stack([values[name] for name in ctx['names']])
            yield dict(transcript_id=tid,codons=codons,q=q,mask=mask,capture=capture)

def frozen_predictions(ctx: dict, arm: str) -> Iterator[tuple[str,np.ndarray,np.ndarray]]:
    """Same mean-of-replica-means convention as the completed audit."""
    path=ctx['snapshot']/'runs'/ctx['tasks'][arm]['task_id']/'predictions/test_predictions.parquet'
    for tid,cells in prediction_groups(path,16):
        by_id={r['dataset_id']:r for r in cells}
        cells=[by_id[ctx['encoding'][d]] for d in ctx['names']]
        mask=np.asarray(cells[0]['profile_mask'],bool)
        logs=np.array([r['log_shape'] for r in cells])[:,mask]
        amps=np.array([r['calibration_log_amplitudes'] for r in cells])
        assert np.array_equal(amps[:,0],amps[:,1])
        mu=np.exp(logs[:,None,:]+amps[:,:,None]).mean(1)
        L=np.asarray(cells[0]['L_bio'])[mask]
        yield tid,normalize(L),mu

def verify_reuse(ctx: dict) -> list[dict]:
    """Authenticate reused evidence without rerunning its finished analyses."""
    old=ROOT/ctx['cfg']['offline']
    manifest=json.loads((old/'provenance_manifest.json').read_text())
    assert manifest['verification_run']['result']['passed']
    paths=[old/name for name in ('report.md','verification.json','per_transcript_recovery.parquet',
           'recovery_summary.csv','paired_recovery_differences.csv','weights.csv','checks.json')]
    expected={r['path']:r['sha256'] for r in manifest['outputs']}
    snapshot=json.loads((ctx['snapshot']/'snapshot.json').read_text())
    expected.update({str((ctx['snapshot']/r['path']).relative_to(ROOT)):r['sha256'] for r in snapshot['files']})
    for arm in ('predicted_unity','predicted_gamma_equal','predicted_gamma_score'):
        folder=ctx['snapshot']/'runs'/ctx['tasks'][arm]['task_id']
        paths.extend([folder/'config.yaml',folder/'predictions/test_predictions.parquet'])
    records=[]
    for p in paths:
        key=str(p.relative_to(ROOT)); sha=digest(p)
        if key in expected: assert sha==expected[key],key
        records.append(dict(path=key,sha256=sha,matched_previous=key in expected))
    return records
