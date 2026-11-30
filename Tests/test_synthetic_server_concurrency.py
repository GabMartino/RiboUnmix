"""Exercise independent family locks without CUDA or model training."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SyntheticServerConcurrencyTests(unittest.TestCase):
    def _fixture(self, project: Path) -> tuple[Path, Path, dict[str, str]]:
        runner = project / "runner.sh"
        shutil.copyfile(ROOT / "run_synthetic_prepared_experiments_server.sh", runner)
        for name in (
            "run_synthetic_controlled_bias.py",
            "run_synthetic_loss_ablation.py",
            "run_synthetic_joint_baselines.py",
            "main_ribounmix_multidataset.py",
        ):
            (project / name).touch()
        python = project / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(
            '#!/bin/bash\n'
            'printf "%s\\n" "$*" >> "$MOCK_CALLS"\n'
            'if [[ "${1:-}" == "-" ]]; then cat >/dev/null; fi\n'
        )
        python.chmod(0o755)
        campaign = project / "campaign"
        campaign.mkdir()
        for group in ("controlled_bias", "loss_ablation", "joint_baselines"):
            (campaign / group).mkdir()
            (campaign / group / "experiment_manifest.json").write_text("{}")
        calls = project / "calls.log"
        env = {
            **os.environ,
            "PROJECT_DIR": str(project),
            "VENV_PATH": str(project / ".venv"),
            "SYNTHETIC_RUN_BASE": str(campaign),
            "GPU_IDS": "0,1",
            "MOCK_CALLS": str(calls),
        }
        return runner, calls, env

    def test_loss_can_run_while_controlled_family_lock_is_held(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            runner, calls, env = self._fixture(project)
            lock_path = project / "campaign/.server_controlled.lock"
            with lock_path.open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = subprocess.run(
                    ["bash", str(runner), "resume-loss"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            tasks = [row for row in calls.read_text().splitlines()
                     if row.startswith("-u run_synthetic_loss_ablation.py")]
            self.assertEqual(len(tasks), 8)

    def test_duplicate_loss_family_is_refused_without_waiting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            runner, calls, env = self._fixture(project)
            lock_path = project / "campaign/.server_loss.lock"
            with lock_path.open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = subprocess.run(
                    ["bash", str(runner), "resume-loss"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            self.assertEqual(result.returncode, 3)
            self.assertIn("duplicate family launch refused", result.stderr)
            self.assertFalse(calls.exists())


if __name__ == "__main__":
    unittest.main()
