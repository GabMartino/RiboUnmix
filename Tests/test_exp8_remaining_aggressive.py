from __future__ import annotations

import csv
import fcntl
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from Tests.test_exp8_parallel_resume import Exp8ParallelResumeTests, RESUME, ROOT

SCRIPT = ROOT / 'resume_real_exp8_remaining_aggressive.slurm'
UNIVIE = ROOT / 'resume_real_exp8_remaining_aggressive_univie.slurm'


class RemainingAggressiveTests(unittest.TestCase):
    def test_fixed_mapping_matches_audit_and_both_clusters(self):
        expected = ['N114/full', 'N080/subset01', 'N080/subset02', 'N080/subset03',
                    'N040/pair02_A', 'N040/pair02_B', 'N040/pair03_A', 'N040/pair03_B',
                    'N020/pair03_A', 'N020/pair03_B']
        for script in (SCRIPT, UNIVIE):
            subprocess.run(['bash', '-n', str(script)], check=True)
            result = subprocess.run(['bash', str(script), '--list-tasks'], cwd=ROOT,
                                    capture_output=True, text=True, check=True)
            rows = [line.split('\t') for line in result.stdout.splitlines()]
            self.assertEqual([row[1] for row in rows], expected)
            self.assertEqual([int(row[0]) for row in rows], list(range(10)))
        with (ROOT / 'Docs/exp8_remaining_audit_20260910.csv').open() as source:
            audit = list(csv.DictReader(source))
        self.assertEqual(sum(row['status'] == 'complete' for row in audit), 24)
        incomplete = sorted((r for r in audit if r['status'] != 'complete'),
                            key=lambda r: int(r['array_index']))
        self.assertEqual([r['task'] for r in incomplete], expected)

    def test_shell_profiles_preserve_design_and_resume_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task, _ = Exp8ParallelResumeTests._write_launcher(root, 'N080/subset01')
            excluded, _ = Exp8ParallelResumeTests._write_launcher(root, 'N040/pair02_B')
            original = (task / 'launch_command.sh').read_bytes()
            cfg = yaml.safe_load((ROOT / 'config/config_ribounmix_multidataset.yaml').read_text())
            cfg['dataset_config'] = {'dataset_path': {'d': 'fixture.parquet'}}
            for token in shlex.split(original.decode()):
                if '=' not in token:
                    continue
                key, value = token.split('=', 1)
                parts = key.lstrip('+').split('.')
                node = cfg
                for part in parts[:-1]:
                    node = node.setdefault(part, {})
                node[parts[-1]] = yaml.safe_load(value)
            (task / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg))
            checkpoints = task / 'checkpoints'
            checkpoints.mkdir()
            torch.save({'epoch': 34, 'global_step': 14525, 'optimizer_states': [{'state': {}}],
                        'lr_schedulers': [{}]}, checkpoints / 'last.ckpt')
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(('RUNTIME_', 'EXP8_RUNTIME_', 'PROFILE_GPU_'))
                   and k not in ('BIAS_GRU_PRECISION', 'BIAS_GRU_TBPTT_WINDOW', 'DETECT_ANOMALY', 'CAPTURE_GRU_FAILURE')}
            env.update(LOAD_PYTHON_MODULE='0', DRY_RUN='1', RUN_ROOT=str(root),
                       PROJECT_DIR=str(ROOT), VENV_PATH=str(Path(sys.executable).absolute().parent.parent),
                       SLURM_ARRAY_TASK_ID='1', SLURM_ARRAY_JOB_ID='test',
                       CUDA_VISIBLE_DEVICES='GPU-test-uuid', OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            for memory, rows, tokens, chunk in [(80, 2048, 1024000, 64),
                                                (64, 1024, 512000, 32),
                                                (24, 256, 128000, 8)]:
                env['PROFILE_GPU_MEMORY_GIB'] = str(memory)
                result = subprocess.run(['bash', str(SCRIPT)], env=env, cwd=ROOT,
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                manifest = json.loads((task / 'resume_manifest.json').read_text())
                command = shlex.split(manifest['command'])
                get = lambda key: RESUME._command_override(command, key)
                self.assertEqual(manifest['resume_mode'], 'exact_full_state')
                self.assertEqual(manifest['checkpoint']['global_step'], 14525)
                self.assertTrue(manifest['saved_config']['hydra_composition_checked'])
                self.assertEqual(get('data.batch_size'), '32')
                self.assertEqual(get('model.gamma_centering.reference.weighting'), 'equal')
                self.assertEqual(get('trainer.precision'), 'bf16-mixed')
                self.assertEqual(get('model.dataset_bias_params.context_gru_precision'), 'float32')
                self.assertEqual(get('data.num_workers'), '0')
                self.assertEqual(get('training.execution_microbatching.max_pair_rows_per_forward'), str(rows))
                self.assertEqual(get('training.execution_microbatching.max_padded_codon_tokens_per_forward'), str(tokens))
                self.assertEqual(get('model.gamma_centering.reference.chunk_size'), str(chunk))
                self.assertEqual(get('model.gamma_centering.reference.chunk_size_override_on_load'), 'true')
                self.assertIsNone(get('trainer.detect_anomaly'))
            env['BIAS_GRU_PRECISION'] = 'inherit'
            env['DETECT_ANOMALY'] = '1'
            env['CAPTURE_GRU_FAILURE'] = '1'
            result = subprocess.run(['bash', str(SCRIPT)], env=env, cwd=ROOT,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = json.loads((task / 'resume_manifest.json').read_text())
            command = shlex.split(manifest['command'])
            self.assertEqual(RESUME._command_override(command, 'trainer.detect_anomaly'), 'true')
            self.assertEqual(RESUME._command_override(command, 'trainer.precision'), 'bf16-mixed')
            self.assertEqual(RESUME._command_override(command, 'model.dataset_bias_params.context_gru_precision'), 'inherit')
            self.assertEqual(json.loads(RESUME._command_override(command, 'model.dataset_bias_params.context_gru_failure_capture_dir')),
                             str(task / 'diagnostics' / 'gru_failures'))
            self.assertIn('inherit keeps the current FP32 protection', result.stdout)
            self.assertEqual(manifest['gru_compute_policy'], 'cuda-amp-gru-fp32-v1')
            self.assertIn('will slow training', result.stdout)
            env.update(BIAS_GRU_TBPTT_WINDOW='1024', CAPTURE_GRU_FAILURE='0', DETECT_ANOMALY='0')
            result = subprocess.run(['bash', str(SCRIPT)], env=env, cwd=ROOT,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = json.loads((task / 'resume_manifest.json').read_text())
            command = shlex.split(manifest['command'])
            self.assertTrue(manifest['saved_config']['hydra_composition_checked'])
            self.assertEqual(manifest['bias_gru_tbptt_window_override'], 1024)
            self.assertEqual(RESUME._command_override(command, 'model.dataset_bias_params.context_gru_tbptt_window'), '1024')
            self.assertEqual(RESUME._command_override(command, 'model.dataset_bias_params.context_gru_precision'), 'inherit')
            self.assertEqual(RESUME._command_override(command, 'trainer.precision'), 'bf16-mixed')
            self.assertEqual((task / 'launch_command.sh').read_bytes(), original)
            self.assertFalse((excluded / 'resume_manifest.json').exists())
            self.assertFalse((task / 'logs/resume_launcher.log').exists())
            with (task / '.resume_slurm.lock').open('w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = subprocess.run(['bash', str(SCRIPT)], env=env, cwd=ROOT,
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 75, result.stderr)

    def test_native_bf16_check_uses_saved_precision_without_changing_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            task = Path(temporary)
            (task / 'resolved_config.yaml').write_text('trainer:\n  precision: bf16-mixed\n')
            with patch.object(torch.cuda, 'is_bf16_supported', return_value=False) as check:
                with self.assertRaisesRegex(ValueError, 'native BF16'):
                    RESUME._check_runtime_gpu_precision([], task)
                check.assert_called_once_with(including_emulation=False)
            with patch.object(torch.cuda, 'is_bf16_supported', return_value=True):
                RESUME._check_runtime_gpu_precision([], task)
            with patch.object(torch.cuda, 'is_bf16_supported') as check:
                RESUME._check_runtime_gpu_precision(['trainer.precision=32-true'], task)
                check.assert_not_called()


if __name__ == '__main__':
    unittest.main()
