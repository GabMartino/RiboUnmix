#!/usr/bin/env python3
"""Prepare a matched mass_conservation=False repeat of the capture campaign.

Reuses the existing training driver and exact prepared counts via symlinks.
No simulation, checkpoint loading, or training takes place during preparation.
The source campaign can be a relocated copy: only documented project/run path
prefixes are remapped. Original configs and results are never modified.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import tempfile
from typing import Any

import yaml

from run_synthetic_capture_experiments import (
    ROOT, file_hash, model_preflight, read_json, verify_prepared, write_json,
)

DEFAULT_DESIGN = ROOT / 'config/experiment_designs/synthetic_capture_massfree.yaml'
# The old snapshot indiscriminately included every Utils/*.py. This standalone
# analysis tool is not imported by training and is no longer distributed.
EXCLUDED_CODE = {'Utils/analyze_validation_overfit_by_sample.py':
                 'Historical standalone validation-analysis tool; not a training dependency.'}


def relocate(value: Any, old_run: Path, new_run: Path, old_project: Path) -> Any:
    """Relocate documented absolute path prefixes, not arbitrary substrings."""
    if isinstance(value, dict):
        return {k: relocate(v, old_run, new_run, old_project) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(v, old_run, new_run, old_project) for v in value]
    if isinstance(value, str) and value.startswith('/'):
        path = Path(value)
        if path.is_relative_to(old_run):
            return str(new_run / path.relative_to(old_run))
        if path.is_relative_to(old_project):
            return str(ROOT / path.relative_to(old_project))
    return value


def scientific_config(config: dict) -> dict:
    """Remove run identity/output locations only; retain all scientific knobs."""
    result = copy.deepcopy(config)
    result.pop('name')
    result['split'].pop('external_panel_name')
    for key in ('checkpoints', 'logs', 'results'):
        result['paths'].pop(key)
    return result


def clone_config(config: dict, task_id: str, output_root: Path) -> dict:
    """Input paths must already be relocated; change one scientific setting."""
    if config['model']['mass_conservation'] is not True:
        raise ValueError('Reference config must have mass_conservation=true')
    if config['experiment']['from_checkpoint'] or config['experiment']['resume_training_state']:
        raise ValueError('Reference must describe fresh training, not a resume override')
    result = copy.deepcopy(config)
    result['name'] = task_id
    result['split']['external_panel_name'] = task_id
    result['model']['mass_conservation'] = False
    for key, folder in (('checkpoints', 'checkpoints'), ('logs', 'logs'), ('results', 'predictions')):
        result['paths'][key] = str(output_root / 'runs' / task_id / folder)
    expected = scientific_config(config)
    expected['model']['mass_conservation'] = False
    if scientific_config(result) != expected:
        raise AssertionError('Unintended scientific difference in mass ablation')
    return result


def build_plan(reference: Path, output: Path, design_path: Path) -> tuple[dict, dict, dict]:
    """Read small metadata/configs only; return plan, configs and input links."""
    if reference == output or reference in output.parents or output in reference.parents:
        raise ValueError('Use separate, non-nested reference and output directories')
    design = yaml.safe_load(design_path.read_text())
    if design['study_id'] != 'synthetic_capture_mass_ablation_v1' or design['mass_conservation'] is not False:
        raise ValueError('Expected the mass_conservation=false capture design')
    original = read_json(reference / 'experiment_manifest.json')
    if original['study_id'] != 'synthetic_capture_experiments_v1' or original['smoke_only']:
        raise ValueError('Need a full prepared capture campaign, not a smoke fixture')
    old_run = Path(original['output_root'])
    old_project = Path(original['tasks'][0]['command'][2]).parent
    expected_cells = {(p, float(c), a) for p in design['panels'] for c in design['depths']
                      for a in design['mean_corrections']}
    configs, tasks, pairing, actual_cells = {}, [], [], set()
    input_hashes = {str(reference / 'experiment_manifest.json'): file_hash(reference / 'experiment_manifest.json'),
                    str(design_path): file_hash(design_path)}
    for source in original['tasks']:
        path = reference / 'runs' / source['task_id'] / 'config.yaml'
        digest = original['prepared_sha256'][str(path.relative_to(reference))]
        if file_hash(path) != digest:
            raise ValueError(f'Reference configuration changed: {path}')
        input_hashes[str(path)] = digest
        config = relocate(yaml.safe_load(path.read_text()), old_run, output, old_project)
        correction = config['model']['mean_correction']
        cell = (source['panel'], float(source['depth']), correction)
        if cell in actual_cells or cell not in expected_cells:
            raise ValueError(f'Duplicate or unexpected source task: {cell}')
        actual_cells.add(cell)
        if config['experiment']['seed'] != design['training_seed']:
            raise ValueError('Reference initialization seed differs from the design')
        if config['callbacks']['best_validation_monitor'] != original['selection_metric']:
            raise ValueError('Reference checkpoint selection differs from its manifest')
        arm = 'full_original' if correction == 'learned' else 'gamma_unity'
        task_id = source['task_id'].replace('capture_', 'capture_massfree_', 1).replace('full_normalized', 'full_original')
        folder = output / 'runs' / task_id
        task = {**source, 'index': len(tasks), 'task_id': task_id, 'arm': arm,
                'paired_reference_task_id': source['task_id'], 'root': str(folder),
                'config': str(folder / 'config.yaml'),
                'command': ['python', '-u', str(ROOT / 'main_ribounmix_synthetic.py'),
                            f'--config-path={folder}', '--config-name=config',
                            f'hydra.run.dir={folder / "hydra"}', 'hydra.job.chdir=false']}
        configs[task_id] = clone_config(config, task_id, output)
        tasks.append(task)
        pairing.append({'index': task['index'], 'task_id': task_id, 'reference_task_id': source['task_id'],
                        'panel': source['panel'], 'depth': source['depth'], 'mean_correction': correction,
                        'scientific_difference': 'model.mass_conservation: true -> false'})
    if actual_cells != expected_cells or len(tasks) != design['expected_tasks']:
        raise ValueError(f'Expected {design["expected_tasks"]} matched tasks; found {len(tasks)}')

    links = {name: reference / name for name in original['prepared_sha256']
             if name.startswith(('data/', 'oracles/')) or name in ('sequences.parquet', 'dataset_encoding.yaml')}
    split_path = reference / 'transcript_split_manifest.json'
    if file_hash(split_path) != original['prepared_sha256']['transcript_split_manifest.json']:
        raise ValueError('Reference split changed')
    input_hashes[str(split_path)] = file_hash(split_path)
    split = read_json(split_path)
    rename = {t['paired_reference_task_id']: t['task_id'] for t in tasks}
    for field in ('panels', 'panel_train_eligible_ids'):
        split[field] = {rename[k]: v for k, v in split[field].items()}
    # Encodings outside the campaign are small immutable inputs. Do not require
    # historical raw simulator files that are not read by this training run.
    for config in configs.values():
        for key, value in config['paths']['encodings'].items():
            if key == 'datasets':
                continue
            path = Path(value)
            prior = next((h for old, h in original['input_sha256'].items()
                          if relocate(old, old_run, output, old_project) == value), None)
            if prior is None or file_hash(path) != prior:
                raise ValueError(f'Unverified training encoding: {path}')
            input_hashes[str(path)] = prior
    plan = copy.deepcopy(original)
    plan.update(output_root=str(output), tasks=tasks, prepared_at=None,
                paired_reference_root=str(reference), variant='mass_conservation_false',
                input_sha256=input_hashes, code_sha256={}, prepared_sha256={},
                pairing=pairing, mass_ablation_design=design,
                excluded_historical_code=EXCLUDED_CODE,
                source_manifest_sha256=file_hash(reference / 'experiment_manifest.json'))
    plan['design']['arms'] = ['full_original', 'gamma_unity']
    plan['design']['mass_conservation'] = False
    plan['limitations'] += [
        'The gamma=1 mass toggle is mathematically redundant for mean-one L; repeated as a numerical control.',
        'Nontrivial equal-log-centered gamma forces the average unnormalized L*gamma mass above one.',
        'H is a descriptive reference, not a guaranteed mass-free optimum.',
        'Counts and oracles are immutable symlinks to the reference campaign; keep those inputs available.',
    ]
    return plan, configs, {'links': links, 'split': split, 'original': original}


def prepare(reference: Path, output: Path, design_path: Path, *, dry_run: bool = False) -> dict:
    plan, configs, inputs = build_plan(reference, output, design_path)
    for task in plan['tasks']:
        correction = configs[task['task_id']]['model']['mean_correction']
        print(f"[{task['index']:02d}] {task['panel']} C={task['depth']:g} gamma={correction} mass_conservation=false", flush=True)
    print(f'{len(plan["tasks"])} fresh fits; same data/split/loss/seed; no checkpoints copied or counts resampled.', flush=True)
    if dry_run:
        return plan
    if output.exists():
        existing = verify_prepared(output)
        if (existing.get('variant') != plan['variant'] or existing['tasks'] != plan['tasks']
                or existing.get('source_manifest_sha256') != plan['source_manifest_sha256']):
            raise ValueError('Output contains a different campaign; choose a new root')
        print(f'Existing verified mass-free campaign: {output}', flush=True)
        return existing
    original = inputs['original']
    for name, digest in original['code_sha256'].items():
        if name in EXCLUDED_CODE:
            continue
        path = ROOT / name
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError(f'Training/source code differs from reference: {name}. Restore the matched version; do not edit hashes.')
        plan['code_sha256'][name] = digest
    plan['code_sha256'][Path(__file__).name] = file_hash(Path(__file__))
    print('Training code matches the reference snapshot. Verifying existing prepared inputs...', flush=True)
    for name, path in inputs['links'].items():
        digest = original['prepared_sha256'][name]
        if file_hash(path) != digest:
            raise ValueError(f'Prepared reference input changed: {path}')
        plan['prepared_sha256'][name] = digest
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f'.{output.name}.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        encoding = yaml.safe_load((reference / 'dataset_encoding.yaml').read_text())
        audit = model_preflight(configs, encoding)
        old_audit_path = reference / 'initialization_audit.json'
        if file_hash(old_audit_path) != original['prepared_sha256']['initialization_audit.json']:
            raise ValueError('Reference initialization audit changed')
        prior = {r['example_task']: r['shared_parameter_sha256'] for r in read_json(old_audit_path)}
        pairing = {t['task_id']: t['paired_reference_task_id'] for t in plan['tasks']}
        for record in audit:
            if record['shared_parameter_sha256'] != prior[pairing[record['example_task']]]:
                raise ValueError('Shared initialization differs from the completed reference run')
        plan['input_sha256'][str(old_audit_path)] = file_hash(old_audit_path)
        with tempfile.TemporaryDirectory(prefix=f'.{output.name}.prepare-', dir=output.parent) as temporary:
            stage = Path(temporary)
            for name, target in inputs['links'].items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(target)
            write_json(stage / 'transcript_split_manifest.json', inputs['split'])
            write_json(stage / 'initialization_audit.json', audit)
            write_json(stage / 'paired_design_audit.json', plan['pairing'])
            for task in plan['tasks']:
                path = stage / 'runs' / task['task_id'] / 'config.yaml'
                path.parent.mkdir(parents=True)
                path.write_text(yaml.safe_dump(configs[task['task_id']], sort_keys=False))
            for path in stage.rglob('*'):
                if path.is_file() and not path.is_symlink():
                    plan['prepared_sha256'][str(path.relative_to(stage))] = file_hash(path)
            plan['prepared_at'] = datetime.now(timezone.utc).isoformat()
            write_json(stage / 'experiment_manifest.json', plan)
            stage.rename(output)
    print(f'Prepared without training: {output}', flush=True)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=DEFAULT_DESIGN)
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--output-root', type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--dry-run', action='store_true')
    actions.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    design_path = args.design.expanduser().resolve()
    design = yaml.safe_load(design_path.read_text())
    reference = (args.reference_root or ROOT / design['reference_root']).expanduser().resolve()
    output = (args.output_root or ROOT / design['output_root']).expanduser().resolve()
    prepare(reference, output, design_path, dry_run=args.dry_run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
