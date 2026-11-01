#!/usr/bin/env python3
"""Compare saved mass-normalized/mass-free capture fits on matched transcripts.

No model is loaded and no profile is rescaled for scoring. Prediction and count
arrays are joined on disk, one panel/depth at a time; only compact scalar results
are loaded for summaries. The legacy export column ``normalized_shape`` contains
the UNNORMALIZED L*gamma product when mass_conservation=False.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import yaml

from prepare_synthetic_capture_massfree import relocate
from analyses.explain_synthetic_capture_gamma import ScalarWriter, expected_nb2_excess_nll, rmse
from analyses.review_synthetic_capture_results import (
    bootstrap, pcc, read_json, reference_profiles, rows, sha256, write_json,
)
from analyses.analyze_synthetic_correction_interventions import nb2_nll
from run_synthetic_capture_bias import depth_name

METRICS = ('L_K_pcc', 'L_K_rmse', 'L_H_pcc', 'L_H_rmse', 'L_arithmetic_pcc',
           'L_arithmetic_rmse', 'library_shape_rmse', 'gamma_log_rmse_to_relative_oracle',
           'count_nb_nll_raw', 'expected_nb2_excess_nll', 'mean_mass_ratio',
           'mean_absolute_mass_error', 'gamma_log_rms')


def transcript_metrics(L: np.ndarray, gamma: np.ndarray, shape: np.ndarray,
                       K: np.ndarray, H: np.ndarray, expected: np.ndarray,
                       counts: np.ndarray, depth: float, alpha: float) -> dict:
    """L [n], gamma/shape/expected [D,n], counts [D,2,n]; unchanged support."""
    if gamma.shape != expected.shape or shape.shape != expected.shape or counts.shape != (*expected.shape[:1], 2, len(K)):
        raise ValueError('Incompatible transcript/library/replica shapes')
    _, log_oracle = reference_profiles(expected)
    result = {}
    for label, target in (('K', K), ('H', H), ('arithmetic', expected.mean(0))):
        result[f'L_{label}_pcc'] = pcc(L, target)
        result[f'L_{label}_rmse'] = rmse(L, target)
    log_gamma = np.log(gamma)
    nll = [nb2_nll(rep, max(float(rep.mean()), 1e-8) * shape[d], alpha)
           for d in range(len(expected)) for rep in counts[d]]
    result.update(
        library_shape_rmse=rmse(shape, expected),
        gamma_log_rmse_to_relative_oracle=rmse(log_gamma, log_oracle),
        count_nb_nll_raw=float(np.mean(nll)),
        expected_nb2_excess_nll=expected_nb2_excess_nll(depth * expected, depth * shape, alpha),
        mean_mass_ratio=float(shape.mean()),
        mean_absolute_mass_error=float(np.abs(shape.mean(1) - 1).mean()),
        gamma_log_rms=float(np.sqrt(np.mean(log_gamma ** 2))),
    )
    return result


def mapped(root: Path, plan: dict, path: str) -> Path:
    return Path(relocate(path, Path(plan['output_root']), root, Path(plan['tasks'][0]['command'][2]).parent))


def analyze(source: Path, reference: Path, output: Path, *, draws: int = 2000,
            seed: int = 42, max_rss_gb: float = 4.) -> None:
    if output.exists():
        raise FileExistsError('Use a fresh analysis output directory')
    if draws < 20:
        raise ValueError('At least 20 bootstrap draws; use 2000 for scientific summaries')
    roots = {'mass_false': source, 'mass_true': reference}
    plans = {label: read_json(root / 'experiment_manifest.json') for label, root in roots.items()}
    if plans['mass_false'].get('variant') != 'mass_conservation_false':
        raise ValueError('Source is not the matched mass-free repeat')
    if plans['mass_false']['source_manifest_sha256'] != sha256(reference / 'experiment_manifest.json'):
        raise ValueError('The supplied reference does not match the paired campaign')
    if any(p['smoke_only'] for p in plans.values()):
        raise ValueError('Smoke fixtures cannot support a scientific analysis')
    hashes, maxima, memory = {}, {}, []

    def verify(path: Path, expected: str) -> None:
        key = str(path.resolve())
        if key not in hashes:
            hashes[key] = sha256(path)
        if hashes[key] != expected:
            raise ValueError(f'Changed input: {path}')

    def close(label: str, actual: np.ndarray, expected: np.ndarray, tolerance: float = 2e-4) -> None:
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f'{label}: invalid shape or nonfinite value')
        delta = float(np.max(np.abs(a - b), initial=0))
        maxima[label] = max(maxima.get(label, 0.), delta)
        if delta > tolerance:
            raise ValueError(f'{label}: {delta:g} exceeds {tolerance:g}')

    def rss(stage: str) -> None:
        value = psutil.Process().memory_info().rss / 2**30
        memory.append({'stage': stage, 'rss_gib': value})
        print(f'{stage}: RSS {value:.3f} GiB', flush=True)
        if value > max_rss_gb:
            raise MemoryError(f'Exceeded --max-rss-gb={max_rss_gb}')

    task_groups, test_ids = {}, None
    for label, plan in plans.items():
        root = roots[label]
        manifest = root / 'experiment_manifest.json'
        verify(manifest, sha256(manifest))
        split_path = root / 'transcript_split_manifest.json'
        verify(split_path, plan['prepared_sha256']['transcript_split_manifest.json'])
        ids = read_json(split_path)['common_test_ids']
        if test_ids is not None and ids != test_ids:
            raise ValueError('Different held-out transcript identities/order')
        test_ids = ids
        for task in plan['tasks']:
            folder = root / 'runs' / task['task_id']
            config_path = folder / 'config.yaml'
            verify(config_path, plan['prepared_sha256'][str(config_path.relative_to(root))])
            cfg = yaml.safe_load(config_path.read_text())
            mass = cfg['model']['mass_conservation']
            if mass != (label == 'mass_true'):
                raise ValueError(f'Mass flag disagrees with campaign: {task["task_id"]}')
            state = read_json(folder / 'execution_status.json') if (folder / 'execution_status.json').exists() else {}
            if state.get('status') != 'complete':
                raise ValueError(f'Finish all fits before the matched analysis: {task["task_id"]} is {state.get("status", "not_started")}')
            if state['experiment_manifest_sha256'] != hashes[str(manifest.resolve())]:
                raise ValueError('Completed status belongs to another campaign')
            correction = cfg['model']['mean_correction']
            key = (task['panel'], float(task['depth']))
            group = task_groups.setdefault(key, {})
            if (label, correction) in group:
                raise ValueError('Duplicate campaign/correction cell')
            group[label, correction] = (task, state)
    expected_cells = {(m, c) for m in roots for c in ('learned', 'unity')}
    if any(set(group) != expected_cells for group in task_groups.values()):
        raise ValueError('Incomplete 2x2 matched design')
    output.mkdir(parents=True)
    schema = [('panel', pa.string()), ('depth', pa.float64()), ('mass_conservation', pa.bool_()),
              ('mean_correction', pa.string()), ('transcript_id', pa.string()), ('gene_id', pa.string()),
              ('n', pa.int32())] + [(m, pa.float64()) for m in METRICS]
    writer = ScalarWriter(output / 'per_transcript.parquet', schema)
    total = 0
    try:
        for (panel, depth), group in task_groups.items():
            oracle_path = reference / 'oracles' / f'{panel}.parquet'
            expected_hash = plans['mass_true']['prepared_sha256'][f'oracles/{panel}.parquet']
            verify(oracle_path, expected_hash)
            verify(source / 'oracles' / f'{panel}.parquet', expected_hash)
            names = plans['mass_true']['panels'][panel]
            dataset_ids = [plans['mass_true']['encoding'][name] for name in names]
            D = len(names)
            with tempfile.TemporaryDirectory(prefix='.join-', dir=output) as tmp:
                db = sqlite3.connect(str(Path(tmp) / 'profiles.sqlite'))
                try:
                    db.execute('PRAGMA cache_size=-16384')
                    db.execute('CREATE TABLE oracle(tid TEXT PRIMARY KEY,gene TEXT,n INT,c BLOB,K BLOB,H BLOB,E BLOB)')
                    db.execute('CREATE TABLE counts(tid TEXT,d INT,y BLOB,PRIMARY KEY(tid,d))')
                    db.execute('CREATE TABLE predictions(tid TEXT,d INT,L BLOB,g BLOB,s BLOB,PRIMARY KEY(tid,d))')
                    seen = set()
                    for r in rows(oracle_path, batch_size=8):
                        tid = r['transcript_id']
                        K, H, E = [np.asarray(r[k], dtype=np.float64) for k in ('K', 'H', 'expected_shapes')]
                        if np.any(E <= 0) or np.any(K <= 0):
                            raise ValueError('Oracle profiles must be positive')
                        close('oracle_H', H, reference_profiles(E)[0], 2e-12)
                        close('oracle_mean', E.mean(1), np.ones(D), 2e-12)
                        c = np.asarray(r['codon_ids'], dtype=np.int64)
                        db.execute('INSERT INTO oracle VALUES(?,?,?,?,?,?,?)',
                                   (tid, r['gene_id'], len(K), c.tobytes(), K.tobytes(), H.tobytes(), E.tobytes()))
                        seen.add(tid)
                    if seen != set(test_ids):
                        raise ValueError('Oracle/test identities differ')
                    for d, name in zip(dataset_ids, names):
                        rel = f'data/{depth_name(depth)}/{name}.parquet'
                        digest = plans['mass_true']['prepared_sha256'][rel]
                        verify(reference / rel, digest)
                        verify(source / rel, digest)
                        for r in rows(reference / rel, ['id', 'ribo_cds_replicas'], 16):
                            if r['id'] in seen:
                                y = np.asarray(r['ribo_cds_replicas'], dtype=np.float64)
                                db.execute('INSERT INTO counts VALUES(?,?,?)', (r['id'], d, y.tobytes()))
                    db.commit()
                    for (label, correction), (task, state) in group.items():
                        if task['datasets'] != names or task['dataset_ids'] != dataset_ids:
                            raise ValueError('Dataset identities/order changed across fits')
                        path = mapped(roots[label], plans[label], state['test_count_predictions'])
                        verify(path, state['output_sha256'][state['test_count_predictions']])
                        db.execute('DELETE FROM predictions')
                        columns = ['transcript_id', 'dataset_id', 'length', 'mask', 'codon_ids', 'L_bio', 'gamma', 'normalized_shape']
                        prediction_rows = 0
                        for r in rows(path, columns, 8):
                            tid, d = r['transcript_id'], r['dataset_id']
                            meta = db.execute('SELECT n,c FROM oracle WHERE tid=?', (tid,)).fetchone()
                            if meta is None or d not in dataset_ids:
                                raise ValueError('Unexpected prediction identity')
                            n, codons = meta
                            if r['length'] != n or r['mask'] != [True] * n or np.asarray(r['codon_ids'], dtype=np.int64).tobytes() != codons:
                                raise ValueError('Prediction coordinate/mask mismatch')
                            L, gamma, shape = [np.asarray(r[k], dtype=np.float64) for k in ('L_bio', 'gamma', 'normalized_shape')]
                            if any(v.shape != (n,) or not np.isfinite(v).all() or np.any(v <= 0) for v in (L, gamma, shape)):
                                raise ValueError('Invalid positive prediction')
                            close('L_mean_one', np.asarray(L.mean()), np.asarray(1.))
                            product = L * gamma
                            expected_shape = product / product.mean() if label == 'mass_true' else product
                            close('decoder_equation', shape, expected_shape)
                            close('positional_gamma_gauge', np.asarray(np.log(gamma).mean()), np.asarray(0.), 2e-5)
                            if correction == 'unity' and not np.array_equal(gamma, np.ones(n)):
                                raise ValueError('Unity intervention is not exact')
                            db.execute('INSERT INTO predictions VALUES(?,?,?,?,?)',
                                       (tid, d, L.tobytes(), gamma.tobytes(), shape.tobytes()))
                            prediction_rows += 1
                        if prediction_rows != len(test_ids) * D:
                            raise ValueError('Incomplete prediction export')
                        db.commit()
                        for index, tid in enumerate(test_ids):
                            gene, n, Kb, Hb, Eb = db.execute('SELECT gene,n,K,H,E FROM oracle WHERE tid=?', (tid,)).fetchone()
                            K, H, E = np.frombuffer(Kb), np.frombuffer(Hb), np.frombuffer(Eb).reshape(D, n)
                            profiles = [db.execute('SELECT L,g,s FROM predictions WHERE tid=? AND d=?', (tid, d)).fetchone() for d in dataset_ids]
                            if any(r is None for r in profiles):
                                raise ValueError('Missing library prediction')
                            L = np.frombuffer(profiles[0][0])
                            for r in profiles[1:]:
                                close('shared_L_library_invariance', L, np.frombuffer(r[0]), 1e-6)
                            gamma = np.stack([np.frombuffer(r[1]) for r in profiles])
                            shape = np.stack([np.frombuffer(r[2]) for r in profiles])
                            close('cross_library_gamma_gauge', np.log(gamma).mean(0), np.zeros(n), 2e-5)
                            raw = [db.execute('SELECT y FROM counts WHERE tid=? AND d=?', (tid, d)).fetchone() for d in dataset_ids]
                            if any(r is None for r in raw):
                                raise ValueError('Missing library counts')
                            counts = np.stack([np.frombuffer(r[0]).reshape(2, n) for r in raw])
                            metrics = transcript_metrics(L, gamma, shape, K, H, E, counts, depth, plans[label]['alpha'])
                            if label == 'mass_false' and metrics['mean_mass_ratio'] < 1 - 2e-4:
                                raise ValueError('Unnormalized product violates the equal-log-reference mass inequality')
                            writer.add({'panel': panel, 'depth': depth, 'mass_conservation': label == 'mass_true',
                                        'mean_correction': correction, 'transcript_id': tid, 'gene_id': gene, 'n': n, **metrics})
                            total += 1
                            if (index + 1) % 500 == 0:
                                rss(f'{panel} C={depth:g} {label}/{correction}: {index+1}/{len(test_ids)}')
                finally:
                    db.close()
    finally:
        writer.close()
    rss('scalar table finalized')
    df = pd.read_parquet(output / 'per_transcript.parquet')
    summary, contrasts = [], []
    keys = ['panel', 'depth', 'mass_conservation', 'mean_correction']
    for key, group in df.groupby(keys):
        for metric in METRICS:
            values = group[metric].to_numpy()
            finite = values[np.isfinite(values)]
            summary.append(dict(zip(keys, key), metric=metric, n_total=len(values), n_valid=len(finite),
                                median=float(np.median(finite)) if len(finite) else np.nan,
                                q25=float(np.quantile(finite, .25)) if len(finite) else np.nan,
                                q75=float(np.quantile(finite, .75)) if len(finite) else np.nan))
    for (panel, depth), group in df.groupby(['panel', 'depth']):
        comparisons = [('learned_minus_unity_mass_false', (False, 'learned'), (False, 'unity')),
                       ('learned_minus_unity_mass_true', (True, 'learned'), (True, 'unity')),
                       ('mass_false_minus_true_learned', (False, 'learned'), (True, 'learned')),
                       ('mass_false_minus_true_unity', (False, 'unity'), (True, 'unity'))]
        for label, left, right in comparisons:
            a = group[(group.mass_conservation == left[0]) & (group.mean_correction == left[1])].set_index('transcript_id').loc[test_ids]
            b = group[(group.mass_conservation == right[0]) & (group.mean_correction == right[1])].set_index('transcript_id').loc[test_ids]
            if not np.array_equal(a.gene_id, b.gene_id):
                raise ValueError('Paired gene identities differ')
            for metric in METRICS:
                med, low, high, n = bootstrap((a[metric] - b[metric]).to_numpy(), a.gene_id.to_numpy(), draws, seed)
                contrasts.append(dict(panel=panel, depth=depth, comparison=label, metric=metric,
                                      n_valid=n, median_paired_difference=med, ci95_low=low, ci95_high=high))
    table = pd.DataFrame(summary)
    table.to_csv(output / 'summary.csv', index=False)
    pd.DataFrame(contrasts).to_csv(output / 'paired_contrasts.csv', index=False)
    pd.DataFrame(memory).to_csv(output / 'memory_log.csv', index=False)
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), source_root=str(source), reference_root=str(reference),
                    scalar_rows=total, matched_transcripts=len(test_ids), input_sha256=hashes, maximum_deviations=maxima,
                    bootstrap_draws=draws, bootstrap_seed=seed, analysis_code_sha256=sha256(Path(__file__)),
                    uncertainty='Whole-transcript/gene bootstrap; conditional on these fitted models and this partition.',
                    scope='No training; no model loading; no profile rescaling; the mass-free exported shape is L*gamma, not mean-one.',
                    H_interpretation='Descriptive geometric reference, not a claimed exact mass-free optimizer target.')
    write_json(output / 'analysis_manifest.json', manifest)
    display = table.pivot(index=keys, columns='metric', values='median').reset_index()
    content = '''<!doctype html><meta charset="utf-8"><title>Capture: matched mass-normalization ablation</title>
<style>body{font:16px/1.6 system-ui;margin:3rem;max-width:1500px;color:#24333d}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ddd}.scroll{overflow-x:auto}</style>
<h1>Capture experiments: output mass normalization</h1>
<p>Four matched fits per mechanism/depth: learned correction or fixed gamma=1, with or without dividing L times gamma by its positional mean. Same counts, folds, loss, seed and selection criterion. The gamma=1 toggle is a consistency control, not an independent biological hypothesis.</p>
<p>Read K recovery, relative-correction recovery, library reconstruction and count-mass error separately. Better count reconstruction alone does not establish removal of common technical bias. H is the geometric reference, not a guaranteed optimum for the mass-free model. No new rescaling is applied to exported profiles.</p>
<p>The equal-reference constraint implies mean across libraries and positions of L times gamma is at least one, and exceeds one for nontrivial gamma. Mass-free results can therefore trade shape fitting against count mass.</p>
<p><a href="summary.csv">Summary</a> · <a href="paired_contrasts.csv">Matched differences and conditional 95% intervals</a> · <a href="analysis_manifest.json">Provenance</a></p><div class="scroll">'''
    (output / 'analysis_report.html').write_text(content + display.to_html(index=False, float_format=lambda v: f'{v:.4f}') + '</div>')
    print(f'Complete matched analysis: {output}', flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--bootstrap-draws', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--max-rss-gb', type=float, default=4.)
    args = parser.parse_args()
    analyze(args.source_root.resolve(), args.reference_root.resolve(), args.output_dir.resolve(),
            draws=args.bootstrap_draws, seed=args.bootstrap_seed, max_rss_gb=args.max_rss_gb)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
