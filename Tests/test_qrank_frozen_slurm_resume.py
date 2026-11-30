"""Exercise the actual launcher's preparation block without Slurm or training."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'run_real_exp8_L_stability_quality_rank.slurm'
ROOT_FILES = ('experiment_manifest.json', 'experiment_split_manifest.json', 'common_test_manifest.json')
TASK_FILES = ('launch_command.sh', 'resolved_config.yaml', 'subset_manifest.json',
              'reliability_reference_manifest.json')


def frozen_fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    for name in ROOT_FILES:
        (root / name).write_text('{}')
    for n in (2, 5, 10, 20, 40, 80, 114):
        task = root / f'N{n:03d}' / 'trainseed42'
        task.mkdir(parents=True)
        for name in TASK_FILES:
            (task / name).write_text('saved input')


class FrozenResumeTests(unittest.TestCase):
    def run_block(self, root, template):
        source = SCRIPT.read_text()
        block = source[source.index('PREPARED_MARKER='):source.index('flock -u 8')]
        preamble = '''set -euo pipefail
PREPARE_ARGS=()
prepare_stub() {
    echo invoked >> "$OUTPUT_ROOT/preparation_calls"
    mkdir -p "$RUN_ROOT"
    cp -r "$TEMPLATE/." "$RUN_ROOT/"
}
'''
        return subprocess.run(['bash', '-c', preamble + block], capture_output=True, text=True,
            env=dict(os.environ, RUN_ROOT=str(root), OUTPUT_ROOT=str(root.parent),
                     RUN_ID='test', ARRAY_JOB='new-array', TRAINING_SEED='42',
                     PYTHON_BIN='prepare_stub', TEMPLATE=str(template)))

    def test_resubmission_preserves_saved_inputs_even_without_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            frozen_fixture(root)
            before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            for marker in (None, 'old-array'):
                if marker:
                    (root / '.array_prepared').write_text(marker)
                result = self.run_block(root, root)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse((root.parent / 'preparation_calls').exists())
                for path, content in before.items():
                    self.assertEqual(path.read_bytes(), content)

    def test_new_run_prepares_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, template = Path(tmp) / 'run', Path(tmp) / 'template'
            frozen_fixture(template)
            for _ in range(2):
                result = self.run_block(root, template)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((Path(tmp) / 'preparation_calls').read_text(), 'invoked\n')

    def test_partial_design_is_not_regenerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            frozen_fixture(root)
            (root / 'N080/trainseed42/resolved_config.yaml').unlink()
            result = self.run_block(root, root)
            self.assertEqual(result.returncode, 2)
            self.assertIn('Incomplete frozen design', result.stderr)
            self.assertFalse((root.parent / 'preparation_calls').exists())


if __name__ == '__main__':
    unittest.main()
