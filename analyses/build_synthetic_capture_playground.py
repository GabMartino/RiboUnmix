"""Refresh saved K, paired TASEP examples and capture banks in the HTML manual."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Utils.synthetic_capture_features import make_coefficients, stable_seed

MANUAL = ROOT / 'Docs/TODO/RiboUnmix_synthetic_capture_data_manual.html'
DESIGN = ROOT / 'config/experiment_designs/synthetic_capture_bias.yaml'
COEFFICIENTS = ROOT / 'Datasets/Synthetic_capture_data/bias_profile/coefficients.json'
TASEP = ROOT / 'Datasets/Synthetic_tasep_capture_data'
CONCENTRATIONS = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_payload() -> dict:
    design = yaml.safe_load(DESIGN.read_text())
    target = ROOT / design['inputs']['kinetics']
    sequence = ROOT / design['inputs']['sequences']
    lengths = {}
    for batch in pq.ParquetFile(target).iter_batches(columns=['transcript_id', 'rib_profile'], batch_size=128):
        for tid, profile in zip(batch.column(0), batch.column(1)):
            lengths[tid.as_py()] = len(profile.values)
    selected = sorted(lengths)[:2]
    for desired in [64, 400, 800, 1500]:
        selected.append(min((t for t in lengths if t not in selected), key=lambda t: (abs(lengths[t] - desired), t)))
    profiles = {}
    for batch in pq.ParquetFile(target).iter_batches(columns=['transcript_id', 'rib_profile'], batch_size=128):
        for tid, profile in zip(batch.column(0), batch.column(1)):
            tid = tid.as_py()
            if tid in selected:
                profiles[tid] = profile.values.to_pylist()
    sequences = {}
    for batch in pq.ParquetFile(sequence).iter_batches(columns=['transcript_id', 'codons'], batch_size=128):
        for tid, codons in zip(batch.column(0), batch.column(1)):
            tid = tid.as_py()
            if tid in selected:
                sequences[tid] = codons.as_py()[:-1]
    for tid in selected:
        assert len(sequences[tid]) == len(profiles[tid])
    manifest_path = TASEP / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (not manifest['complete'] or manifest['post_capture_normalization']
            or manifest['occupancy_scale'] != 'mean_one_before_capture'
            or manifest['replica_exposures'] != [1.0, 1.0]):
        raise ValueError('This playground expects the completed default TASEP collection.')
    biology_path = TASEP / 'biological_references.parquet'
    occupancy_path = TASEP / 'artificial_ground_truth_tasep_occupancy_replicates.parquet'
    biology = {}
    for batch in pq.ParquetFile(biology_path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            if row['transcript_id'] in selected:
                biology[row['transcript_id']] = row
    if set(biology) != set(selected):
        raise ValueError('Missing TASEP example.')
    for tid, row in biology.items():
        if any(len(row[key]) != len(profiles[tid]) for key in ['q_rep1', 'q_rep2', 'q_bar']):
            raise ValueError(f'Misaligned TASEP example: {tid}')
    banks = {}
    saved = json.loads(COEFFICIENTS.read_text())
    for seed in [20260930, 20261009]:
        for k in [3, 4]:
            d = {**design, 'coefficient_seed': seed, 'motif_length': k}
            coeff = make_coefficients(d, d['feature_frequencies'])
            if seed == 20260930 and k == 3:
                assert coeff == saved, 'Saved coefficients differ from the generator; do not label defaults as exact.'
                coeff = saved
            mixture_bank = {}
            for concentration in CONCENTRATIONS:
                rng = np.random.Generator(np.random.PCG64(stable_seed(seed, 'coefficients', 'mixtures')))
                mixture_bank[str(concentration)] = rng.dirichlet(np.full(10, concentration), size=4).tolist()
            banks[f'{seed}:{k}'] = {**coeff, 'mixture_bank': mixture_bank}
    return {
        'schema_version': 2,
        'examples': [{'id': tid, 'codons': sequences[tid], 'K': profiles[tid],
                      'q_replicas': [biology[tid]['q_rep1'], biology[tid]['q_rep2']],
                      'raw_occupancy_means': biology[tid]['raw_occupancy_means']}
                     for tid in selected],
        'banks': banks,
        'boundaries': design['candidate_boundaries'],
        'libraries': design['libraries'],
        'provenance': {
            'selection': 'First two sorted target IDs, then nearest distinct transcript lengths to 64, 400, 800, and 1500 codons; no selection on bias or model performance.',
            'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in [target, sequence, DESIGN, COEFFICIENTS,
                biology_path, occupancy_path, manifest_path, TASEP / 'yield_summary.json',
                ROOT / 'run_synthetic_tasep_capture_bias.py',
                ROOT / 'Utils/synthetic_capture_features.py']},
            'biology': 'Actual saved q_rep1 and q_rep2 in mean-one units before capture. K is a reference only.',
            'current_means': 'E * q_replica * capture, replica exposure multipliers both 1; no product normalization.',
            'default_coefficients': 'Saved collection; PCG64 seed 20260930, 3-base motifs.',
            'alternative_coefficients': 'Same Python generator and addressed PCG64 streams; seed 20261009 and/or 4-base motifs.',
            'mixtures': 'Same addressed PCG64 stream resampled at each of seven stated Dirichlet concentrations.',
            'noise': 'Browser gamma-Poisson NB2 with a separate deterministic PRNG. Distributional illustration, not replay of stored count files.',
            'software': {'numpy': np.__version__, 'pyarrow': pq.__version__ if hasattr(pq, '__version__') else __import__('pyarrow').__version__},
        },
    }


def main() -> None:
    payload = json.dumps(build_payload(), separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    source = MANUAL.read_text()
    pattern = r'(<script id="capture-lab-data" type="application/json">).*?(</script>)'
    updated, count = re.subn(pattern, lambda match: match[1] + payload + match[2], source, flags=re.S)
    if count != 1:
        raise ValueError('Expected one embedded playground payload.')
    MANUAL.write_text(updated)
    print(f'Refreshed {MANUAL.relative_to(ROOT)}: 6 K profiles and their 12 saved TASEP replicas, '
          '4 coefficient banks, 7 mixture concentrations.')


if __name__ == '__main__':
    main()
