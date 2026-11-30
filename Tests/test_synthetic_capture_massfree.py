"""Frozen-config repeat, raw-product scoring, and the mass-constraint caveat."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from prepare_synthetic_capture_massfree import (
    ROOT, build_plan, prepare, relocate,
)
from run_synthetic_capture_experiments import file_hash, make_config, read_json, write_json
from analyses.analyze_synthetic_capture_mass_ablation import analyze, transcript_metrics
from analyses.review_synthetic_capture_results import reference_profiles


def fixture(root: Path) -> tuple[Path, Path]:
    """Two libraries/two transcripts; tiny fake exports, never training results."""
    reference = root / 'reference'
    reference.mkdir()
    old = Path('/previous/server/results/reference')
    names = ['library_A', 'library_B']
    base = yaml.safe_load((ROOT / 'config/config_ribounmix_synthetic.yaml').read_text())
    design = yaml.safe_load((ROOT / 'config/experiment_designs/synthetic_capture_experiments.yaml').read_text())
    tasks, initial = [], []
    for arm, correction in [('full_normalized', 'learned'), ('gamma_unity', 'unity')]:
        tid = f'capture_fixture_depth2_{arm}_seed42'
        task = dict(index=len(tasks), task_id=tid, panel='fixture', depth=2., arm=arm,
                    datasets=names, dataset_ids=[0, 1], alpha=.1, root=str(old / 'runs' / tid),
                    config=str(old / 'runs' / tid / 'config.yaml'),
                    command=['python', '-u', '/previous/server/main_ribounmix_synthetic.py'])
        cfg = make_config(base, design, old, task, names)
        path = reference / 'runs' / tid / 'config.yaml'
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(cfg))
        tasks.append(task)
        initial.append(dict(example_task=tid, shared_parameter_sha256='fixture-initialization'))
    split = dict(panels={t['task_id']: names for t in tasks},
                 panel_train_eligible_ids={t['task_id']: ['train'] for t in tasks},
                 common_validation_ids=['validation'], common_test_ids=['t1', 't2'])
    write_json(reference / 'transcript_split_manifest.json', split)
    write_json(reference / 'initialization_audit.json', initial)
    (reference / 'dataset_encoding.yaml').write_text(yaml.safe_dump(dict(zip(names, [0, 1]))))
    (reference / 'sequences.parquet').write_bytes(b'fixture-never-read-by-training')
    (reference / 'oracles').mkdir()
    K = np.array([.5, 1., 1.5])
    gamma = np.exp(np.array([[-.3, 0, .3], [.3, 0, -.3]]))
    expected = K * gamma
    expected /= expected.mean(1, keepdims=True)
    H, _ = reference_profiles(expected)
    pq.write_table(pa.Table.from_pylist([
        dict(transcript_id=t, gene_id='g' + t, codon_ids=[1, 2, 3], K=K.tolist(), H=H.tolist(), expected_shapes=expected.tolist())
        for t in split['common_test_ids']]), reference / 'oracles/fixture.parquet')
    folder = reference / 'data/2_per_codon'
    folder.mkdir(parents=True)
    for name in names:
        pq.write_table(pa.Table.from_pylist([
            dict(id=t, ribo_cds_replicas=[[0, 2, 4], [1, 2, 3]]) for t in split['common_test_ids']]), folder / f'{name}.parquet')
    input_hashes = {v: file_hash(Path(v)) for k, v in cfg['paths']['encodings'].items() if k != 'datasets'}
    prepared = {str(p.relative_to(reference)): file_hash(p) for p in reference.rglob('*') if p.is_file()}
    plan = dict(study_id='synthetic_capture_experiments_v1', smoke_only=False, output_root=str(old), tasks=tasks,
                prepared_sha256=prepared, input_sha256=input_hashes, code_sha256={},
                design=dict(arms=['full_normalized', 'gamma_unity']), selection_metric='val_nb_nll_raw',
                panels={'fixture': names}, encoding=dict(zip(names, [0, 1])), alpha=.1, limitations=[])
    write_json(reference / 'experiment_manifest.json', plan)
    contract = dict(study_id='synthetic_capture_mass_ablation_v1', mass_conservation=False, training_seed=42,
                    expected_tasks=2, panels=['fixture'], depths=[2.], mean_corrections=['learned', 'unity'])
    design_path = root / 'design.yaml'
    design_path.write_text(yaml.safe_dump(contract))
    return reference, design_path


def fake_preflight(configs: dict, encoding: dict) -> list[dict]:
    return [dict(example_task=task_id, shared_parameter_sha256='fixture-initialization') for task_id in configs]


def complete_fixture(root: Path, mass: bool) -> None:
    plan = read_json(root / 'experiment_manifest.json')
    K = np.array([.5, 1., 1.5])
    for task in plan['tasks']:
        gamma = np.exp(np.array([[-.3, 0, .3], [.3, 0, -.3]])) if task['arm'] != 'gamma_unity' else np.ones((2, 3))
        product = K * gamma
        shapes = product / product.mean(1, keepdims=True) if mass else product
        data = [dict(transcript_id=tid, dataset_id=d, length=3, mask=[True] * 3, codon_ids=[1, 2, 3],
                     L_bio=K.tolist(), gamma=gamma[d].tolist(), normalized_shape=shapes[d].tolist())
                for tid in ['t2', 't1'] for d in [1, 0]]  # Deliberately not oracle order.
        folder = root / 'runs' / task['task_id']
        prediction = folder / 'test.parquet'
        pq.write_table(pa.Table.from_pylist(data), prediction)
        state = dict(status='complete', exit_code=0, experiment_manifest_sha256=file_hash(root / 'experiment_manifest.json'),
                     test_count_predictions=str(prediction), output_sha256={str(prediction): file_hash(prediction)})
        write_json(folder / 'execution_status.json', state)


class CaptureMassAblationTests(unittest.TestCase):
    def test_relocates_only_documented_path_prefixes(self):
        value = {'a': '/old/project/results/run/data/a', 'b': '/old/project/enc.yaml',
                 'c': '/old/project_suffix/enc.yaml', 'd': 'not a path /old/project'}
        r = relocate(value, Path('/old/project/results/run'), Path('/new/run'), Path('/old/project'))
        self.assertEqual(r['a'], '/new/run/data/a')
        self.assertEqual(r['b'], str(ROOT / 'enc.yaml'))
        self.assertEqual(r['c'], value['c'])
        self.assertEqual(r['d'], value['d'])

    def test_plan_changes_only_mass_and_preserves_both_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference, design = fixture(Path(tmp))
            output = Path(tmp) / 'massfree'
            plan, configs, inputs = build_plan(reference, output, design)
            self.assertFalse(output.exists())
            self.assertEqual(len(plan['tasks']), 2)
            self.assertEqual({c['model']['mean_correction'] for c in configs.values()}, {'learned', 'unity'})
            for task in plan['tasks']:
                cfg = configs[task['task_id']]
                self.assertIs(cfg['model']['mass_conservation'], False)
                self.assertFalse(cfg['experiment']['from_checkpoint'])
                self.assertEqual(cfg['callbacks']['best_validation_monitor'], 'val_nb_nll_raw')
                self.assertTrue(cfg['paths']['sequences_path'].startswith(str(output)))
            self.assertEqual(inputs['split']['common_test_ids'], ['t1', 't2'])
            self.assertEqual(set(inputs['split']['panels']), set(configs))
            with self.assertRaisesRegex(ValueError, 'separate'):
                build_plan(reference, reference / 'nested', design)

    def test_prepare_isolated_idempotent_and_refuses_modified_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference, design = fixture(Path(tmp))
            original = file_hash(reference / 'experiment_manifest.json')
            output = Path(tmp) / 'massfree'
            with patch('prepare_synthetic_capture_massfree.model_preflight', fake_preflight):
                first = prepare(reference, output, design)
                second = prepare(reference, output, design)
            self.assertEqual(first, second)
            self.assertEqual(original, file_hash(reference / 'experiment_manifest.json'))
            self.assertTrue((output / 'data/2_per_codon/library_A.parquet').is_symlink())
            self.assertFalse(list(output.rglob('*.ckpt')))
            (reference / 'sequences.parquet').write_bytes(b'changed fixture')
            with self.assertRaisesRegex(ValueError, 'Prepared file changed'):
                prepare(reference, output, design)

    def test_raw_product_error_is_not_silently_normalized(self):
        K = np.array([.5, 1., 1.5])
        gamma = np.exp(np.array([[-.3, 0, .3], [.3, 0, -.3]]))
        product = K * gamma
        expected = product / product.mean(1, keepdims=True)
        H, _ = reference_profiles(expected)
        counts = np.ones((2, 2, 3)) * 2
        massfree = transcript_metrics(K, gamma, product, K, H, expected, counts, 2., .1)
        normalized = transcript_metrics(K, gamma, expected, K, H, expected, counts, 2., .1)
        self.assertGreater(massfree['library_shape_rmse'], 0)
        self.assertGreater(massfree['mean_mass_ratio'], 1)
        self.assertGreater(massfree['expected_nb2_excess_nll'], 0)
        self.assertAlmostEqual(normalized['library_shape_rmse'], 0)
        self.assertAlmostEqual(normalized['mean_mass_ratio'], 1)
        self.assertAlmostEqual(normalized['expected_nb2_excess_nll'], 0)

    def test_mass_inequality_and_unity_equivalence(self):
        K = np.array([.5, 1., 1.5])
        scores = np.array([[-.3, 0, .3], [.3, 0, -.3]])
        gamma = np.exp(scores)
        np.testing.assert_allclose(np.log(gamma).mean(0), 0, atol=1e-14)
        np.testing.assert_allclose(np.log(gamma).mean(1), 0, atol=1e-14)
        self.assertGreater(float((K * gamma).mean()), 1.)
        np.testing.assert_allclose(K, K / K.mean())

    def test_incomplete_fits_stop_analysis_before_any_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference, design = fixture(Path(tmp))
            output = Path(tmp) / 'massfree'
            with patch('prepare_synthetic_capture_massfree.model_preflight', fake_preflight):
                prepare(reference, output, design)
            analysis = Path(tmp) / 'analysis'
            with self.assertRaisesRegex(ValueError, 'not_started'):
                analyze(output, reference, analysis, draws=20)
            self.assertFalse(analysis.exists())

    def test_end_to_end_disk_join_and_four_way_scalar_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference, design = fixture(Path(tmp))
            output = Path(tmp) / 'massfree'
            with patch('prepare_synthetic_capture_massfree.model_preflight', fake_preflight):
                prepare(reference, output, design)
            complete_fixture(reference, True)
            complete_fixture(output, False)
            analysis = Path(tmp) / 'analysis'
            analyze(output, reference, analysis, draws=20)
            values = pq.read_table(analysis / 'per_transcript.parquet').to_pylist()
            self.assertEqual(len(values), 8)
            self.assertEqual({(r['mass_conservation'], r['mean_correction']) for r in values},
                             {(m, c) for m in [True, False] for c in ['learned', 'unity']})
            for row in values:
                if not row['mass_conservation'] and row['mean_correction'] == 'learned':
                    self.assertGreater(row['mean_mass_ratio'], 1.)
                else:
                    self.assertAlmostEqual(row['mean_mass_ratio'], 1.)
            self.assertTrue((analysis / 'analysis_report.html').is_file())


if __name__ == '__main__':
    unittest.main()
