from __future__ import annotations

import contextlib
import fcntl
import io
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

from Tests import test_resume_real_experiment_from_checkpoints as resume_tests


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "resume_real_exp8_N020_N040_N080_array.slurm"
RESUME = resume_tests.RESUME


class Exp8ParallelResumeTests(unittest.TestCase):
    def test_frozen_array_has_exactly_the_eleven_missing_runs(self):
        result = subprocess.run(["bash", str(SCRIPT), "--list-tasks"],
                                capture_output=True, text=True, check=True)
        rows = [line.split("\t") for line in result.stdout.splitlines()]
        self.assertEqual([int(row[0]) for row in rows], list(range(11)))
        expected = {f"N080/subset{i:02d}" for i in (1, 2, 3)}
        expected.update(f"N040/pair{i:02d}_{side}" for i in (1, 2, 3) for side in "AB")
        expected.update(("N020/pair03_A", "N020/pair03_B"))
        self.assertEqual({row[1] for row in rows}, expected)
        self.assertEqual(len({row[2] for row in rows}), 11)
        for _, relative, run_id in rows:
            self.assertEqual(run_id, "real_exp8_" + relative.replace("/", "_"))

    def test_inherit_preserves_slurm_gpu_masks_without_modifying_parent(self):
        self.assertEqual(RESUME._gpus("inherit"), ["inherit"])
        for mask in ("2", "0", "GPU-abcd-1234", "MIG-abcd-1234"):
            with self.subTest(mask=mask), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask}):
                self.assertEqual(RESUME._gpu_environment("inherit")["CUDA_VISIBLE_DEVICES"], mask)
                self.assertEqual(RESUME._gpu_environment("1")["CUDA_VISIBLE_DEVICES"], "1")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], mask)
        for value in ("0,0", "inherit,0", "", "GPU-1234"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RESUME._gpus(value)

    @staticmethod
    def _write_launcher(root: Path, relative: str):
        task = root / relative
        task.mkdir(parents=True)
        run_id = "real_exp8_" + relative.replace("/", "_")
        (task / "launch_command.sh").write_text(
            f"{sys.executable} -u {ROOT / 'main_ribounmix_multidataset.py'} "
            f"name={run_id} +orchestrator.N={int(relative[1:4])} "
            "data.batch_size=32 loss.experiment_mode=standard_nb "
            "trainer.precision=bf16-mixed "
            "model.gamma_centering.reference.weighting=equal "
            "model.gamma_centering.reference.chunk_size=16 "
            "training.grouped_optimizer_batch.target_unique_transcripts_per_optimizer_step=32 "
            "training.grouped_optimizer_batch.max_accumulate_grad_batches=32 "
            "training.execution_microbatching.max_pair_rows_per_forward=512 "
            "training.execution_microbatching.max_padded_codon_tokens_per_forward=256000 "
            "trainer.log_every_n_steps=25\n",
            encoding="utf-8",
        )
        return task, run_id

    def test_separate_summary_paths_do_not_overwrite_other_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = [self._write_launcher(root, relative) for relative in
                     ("N040/pair01_A", "N080/subset01")]
            original = root / "resume_training_summary.json"
            original.write_text('{"original": true}\n')
            for task, run_id in tasks:
                summary = task / "logs" / "resume_summary_job.json"
                with patch.object(RESUME, "_launch", return_value={
                    "run_id": run_id, "gpu": "inherit", "return_code": 0, "completed": True
                }) as launch, contextlib.redirect_stdout(io.StringIO()):
                    status = RESUME.main([
                        "--run-root", str(root), "--include-run-ids", run_id,
                        "--gpus", "inherit", "--summary-path", str(summary),
                    ])
                    launch.assert_called_once()
                self.assertEqual(status, 0)
                payload = json.loads(summary.read_text())
                self.assertEqual([row["run_id"] for row in payload["statuses"]], [run_id])
            self.assertEqual(json.loads(original.read_text()), {"original": True})
            for task, run_id in tasks:
                payload = json.loads((task / "logs" / "resume_summary_job.json").read_text())
                self.assertEqual(payload["statuses"][0]["run_id"], run_id)

    def test_array_shell_dry_run_selects_one_run_without_loading_a_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task, run_id = self._write_launcher(root, "N040/pair02_B")
            # Also include a different run: the array must not prepare it.
            excluded, _ = self._write_launcher(root, "N080/subset01")
            env = os.environ.copy()
            for setting in ("MAX_PAIR_ROWS_PER_FORWARD", "MAX_PADDED_CODON_TOKENS_PER_FORWARD",
                            "LOG_EVERY_N_STEPS"):
                env.pop(setting, None)
            env.update({
                "LOAD_PYTHON_MODULE": "0", "DRY_RUN": "1",
                "RUN_ROOT": str(root), "PROJECT_DIR": str(ROOT),
                "VENV_PATH": str(Path(sys.executable).absolute().parent.parent),
                "SLURM_ARRAY_TASK_ID": "6", "SLURM_ARRAY_JOB_ID": "test123",
                "CUDA_VISIBLE_DEVICES": "GPU-test-uuid",
                "BIAS_GRU_PRECISION": "float32", "DATA_NUM_WORKERS": "0",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            })
            result = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=ROOT,
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Tasks: 1 total", result.stdout)
            self.assertIn("Allocated CUDA mask (preserved): GPU-test-uuid", result.stdout)
            manifest = json.loads((task / "resume_manifest.json").read_text())
            self.assertEqual(manifest["run_id"], run_id)
            self.assertEqual(manifest["resume_mode"], "fresh_start")
            self.assertEqual(manifest["bias_gru_precision_override"], "float32")
            self.assertEqual(manifest["data_num_workers_override"], 0)
            self.assertFalse((excluded / "resume_manifest.json").exists())
            self.assertFalse((task / "logs" / "resume_launcher.log").exists())
            saved_command = shlex.split(manifest["command"])
            execution_prefix = "training.execution_microbatching."
            self.assertEqual(RESUME._command_override(saved_command, execution_prefix +
                                                     "max_pair_rows_per_forward"), "512")
            self.assertEqual(RESUME._command_override(saved_command, execution_prefix +
                                                     "max_padded_codon_tokens_per_forward"), "256000")

            # Test the actual shell -> helper -> resume argv path, including
            # a full-state checkpoint. No model or trainer is instantiated.
            checkpoint = task / "checkpoints" / "last.ckpt"
            checkpoint.parent.mkdir()
            torch.save({"epoch": 5, "global_step": 2466, "optimizer_states": [{"state": {}}],
                        "lr_schedulers": [{}]}, checkpoint)
            original_launch = (task / "launch_command.sh").read_bytes()
            env.update({"MAX_PAIR_ROWS_PER_FORWARD": "1024",
                        "MAX_PADDED_CODON_TOKENS_PER_FORWARD": "512000",
                        "LOG_EVERY_N_STEPS": "50"})
            faster = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=ROOT,
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(faster.returncode, 0, faster.stdout + faster.stderr)
            manifest = json.loads((task / "resume_manifest.json").read_text())
            command = shlex.split(manifest["command"])
            self.assertEqual(manifest["resume_mode"], "exact_full_state")
            self.assertEqual(manifest["checkpoint"]["global_step"], 2466)
            expected = {
                execution_prefix + "max_pair_rows_per_forward": "1024",
                execution_prefix + "max_padded_codon_tokens_per_forward": "512000",
                "trainer.log_every_n_steps": "50",
                "experiment.resume_training_state": "true",
                "experiment.resume_checkpoint_path": str(checkpoint),
                "experiment.allow_weights_only_resume": "false",
                "model.dataset_bias_params.context_gru_precision": "float32",
                "data.batch_size": "32", "loss.experiment_mode": "standard_nb",
                "trainer.precision": "bf16-mixed",
                "model.gamma_centering.reference.weighting": "equal",
                "model.gamma_centering.reference.chunk_size": "16",
                "training.grouped_optimizer_batch.target_unique_transcripts_per_optimizer_step": "32",
                "training.grouped_optimizer_batch.max_accumulate_grad_batches": "32",
            }
            for key, value in expected.items():
                matches = [token.split("=", 1)[1] for token in command
                           if token.lstrip("+").startswith(key + "=")]
                self.assertEqual(matches, [value], key)
            self.assertIn("pair rows=1024, padded codon tokens=512000", faster.stdout)
            self.assertEqual((task / "launch_command.sh").read_bytes(), original_launch)
            self.assertFalse((excluded / "resume_manifest.json").exists())
            self.assertFalse((task / "logs" / "resume_launcher.log").exists())
            before = (task / "resume_manifest.json").read_bytes()
            with (task / ".resume_slurm.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                duplicate = subprocess.run(["bash", str(SCRIPT)], env=env, cwd=ROOT,
                                           capture_output=True, text=True, timeout=10)
                self.assertEqual(duplicate.returncode, 75, duplicate.stdout + duplicate.stderr)
                self.assertEqual((task / "resume_manifest.json").read_bytes(), before)

    def test_invalid_execution_overrides_fail_before_environment_setup(self):
        settings = ("MAX_PAIR_ROWS_PER_FORWARD", "MAX_PADDED_CODON_TOKENS_PER_FORWARD",
                    "LOG_EVERY_N_STEPS")
        for setting in settings:
            for value in ("0", "-1", "1.5", "abc"):
                with self.subTest(setting=setting, value=value):
                    env = os.environ.copy()
                    for name in settings:
                        env.pop(name, None)
                    env.update({"SLURM_ARRAY_TASK_ID": "6", "DRY_RUN": "1", setting: value})
                    result = subprocess.run(["bash", str(SCRIPT)], env=env,
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(setting + " must be a positive integer", result.stderr)

    def test_invalid_array_index_fails_before_environment_setup(self):
        for index in ("", "11", "-1", "abc", "999999999999999"):
            env = {**os.environ, "SLURM_ARRAY_TASK_ID": index, "LOAD_PYTHON_MODULE": "0"}
            result = subprocess.run(["bash", str(SCRIPT)], env=env,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
