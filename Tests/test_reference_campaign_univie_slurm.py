"""Exercise launch argument/visibility contracts without Slurm or GPU allocation."""
from pathlib import Path
import os
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
PREPARE = "prepare_reproducibility_reference_campaign_univie.slurm"
RUN = "run_reproducibility_reference_campaign_univie.slurm"
SUBMIT = "submit_reproducibility_reference_campaign_univie.sh"

# Exported Bash functions replace cluster commands, not the scripts under test.
# The Python stub prints argv and visibility, then simulates a readiness result.
CLUSTER_STUBS = r'''
module() { printf 'MODULE:%s\n' "$*"; }
source() { printf 'ACTIVATE:%s\n' "$1"; }
python() {
    printf 'PYTHON_ARG:%s\n' "$@"
    printf 'CUDA_VISIBLE:%s\n' "${CUDA_VISIBLE_DEVICES-unset}"
    return "${STUB_PREFLIGHT_STATUS:-0}"
}
srun() { printf 'SRUN:%s\n' "$1"; shift; "$@"; }
sbatch() { printf 'SBATCH_ARG:%s\n' "$@"; }
mkdir() { :; }
export -f module source python srun sbatch mkdir
bash "$@"
'''


class UnivieCampaignLauncherTests(unittest.TestCase):
    def launch(self, script, *args, **extra_env):
        env = dict(os.environ)
        for name in (
            "SLURM_ARRAY_TASK_ID", "APPROVED_PLAN_HASH", "APPROVED_PARTITION_MANIFEST",
            "MAX_NEW_TRAININGS", "AUTHORIZE_TRAINING", "CAMPAIGN_STAGE", "CAMPAIGN",
            "QUALITY_RANKING_TABLE", "RESUME_PREPARATION", "RESUME_CAMPAIGN", "NO_TEX",
            "TASK_INDEX", "START_TASK_INDEX", "MAX_CONCURRENT",
        ):
            env.pop(name, None)
        env.update(PROJECT_DIR=str(ROOT), CAMPAIGN_ROOT=str(ROOT / "results/test_campaign"),
                   CUDA_VISIBLE_DEVICES="GPU-scheduler-assigned-uuid", **extra_env)
        return subprocess.run(
            ["bash", "-c", CLUSTER_STUBS, "test-cluster", str(ROOT / script), *args],
            env=env, cwd=ROOT, text=True, capture_output=True,
        )

    def test_shell_syntax_and_resource_contract(self):
        for name in (PREPARE, RUN, SUBMIT):
            result = subprocess.run(["bash", "-n", str(ROOT / name)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        for name in (PREPARE, RUN):
            content = (ROOT / name).read_text()
            self.assertIn("#SBATCH --exclude=dgx1", content)
            self.assertIn("#SBATCH --partition=p_csunivie_gres", content)
            self.assertNotIn("/leonardo_scratch", content)
            self.assertIn("#SBATCH --output=results/", content)
        self.assertNotIn("#SBATCH --gres=gpu", (ROOT / PREPARE).read_text())
        self.assertIn("#SBATCH --gres=gpu:1", (ROOT / RUN).read_text())

    def test_preparation_is_cpu_dry_run_with_six_component_ranking(self):
        result = self.launch(PREPARE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MODULE:load python/3.11", result.stdout)
        self.assertIn("queueing_riboai_venv/bin/activate", result.stdout)
        self.assertIn("HEK_riboseq_profile_quality_rank.tsv", result.stdout)
        self.assertNotIn("quality_rank_components.tsv", result.stdout)
        self.assertIn("PYTHON_ARG:--dry-run", result.stdout)
        self.assertIn("CUDA_VISIBLE:\n", result.stdout)
        self.assertNotIn("PYTHON_ARG:--authorize-training", result.stdout)
        self.assertNotIn("SBATCH_ARG:", result.stdout)

    def test_report_does_not_repeat_preparation(self):
        result = self.launch(PREPARE, CAMPAIGN_STAGE="report")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PYTHON_ARG:report", result.stdout)
        self.assertNotIn("PYTHON_ARG:--partition-seed", result.stdout)
        self.assertNotIn("PYTHON_ARG:--ranking-table", result.stdout)

    def test_preparation_cannot_select_training_stage(self):
        result = self.launch(PREPARE, CAMPAIGN_STAGE="run")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("SRUN:", result.stdout)

    def test_preflight_preserves_visibility_and_never_calls_srun(self):
        result = self.launch(RUN, "--check-only", APPROVED_PLAN_HASH="approved-hash",
                             APPROVED_PARTITION_MANIFEST="/a path/partition.json",
                             MAX_NEW_TRAININGS="8", AUTHORIZE_TRAINING="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CUDA_VISIBLE:GPU-scheduler-assigned-uuid", result.stdout)
        self.assertIn("PYTHON_ARG:inherit", result.stdout)
        self.assertIn("PYTHON_ARG:/a path/partition.json", result.stdout)
        self.assertIn("PYTHON_ARG:--authorize-training", result.stdout)
        self.assertIn("PYTHON_ARG:--dry-run", result.stdout)
        self.assertNotIn("SRUN:", result.stdout)
        self.assertNotIn("SBATCH_ARG:", result.stdout)

    def test_launcher_does_not_supply_implicit_approval_or_budget(self):
        result = self.launch(RUN, "--check-only")
        self.assertNotIn("PYTHON_ARG:--authorize-training", result.stdout)
        self.assertNotIn("PYTHON_ARG:--max-new-trainings", result.stdout)

    def test_failed_preflight_cannot_submit_or_start_training(self):
        for script in (RUN, SUBMIT):
            result = self.launch(script, STUB_PREFLIGHT_STATUS="2")
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("SRUN:", result.stdout)
            self.assertNotIn("SBATCH_ARG:", result.stdout)

    def test_array_selects_exactly_one_task(self):
        result = self.launch(RUN, SLURM_ARRAY_TASK_ID="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('PYTHON_ARG:--task-index\nPYTHON_ARG:0',result.stdout)
        self.assertEqual(result.stdout.count('SRUN:'),1)

    def test_nonarray_job_requires_explicit_task(self):
        result = self.launch(RUN)
        self.assertEqual(result.returncode,2)
        self.assertIn('Select one task',result.stderr)

    def test_submission_occurs_only_after_successful_preflight(self):
        result = self.launch(SUBMIT, MAX_NEW_TRAININGS='8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(result.stdout.index("PYTHON_ARG:--dry-run"),
                        result.stdout.index("SBATCH_ARG:"))
        self.assertIn("SBATCH_ARG:--export=ALL", result.stdout)
        self.assertIn(f"SBATCH_ARG:--chdir={ROOT}", result.stdout)
        self.assertIn('SBATCH_ARG:--array=0-7%4',result.stdout)

    def test_remaining_milestone_range(self):
        result = self.launch(SUBMIT, MAX_NEW_TRAININGS='48', START_TASK_INDEX='8')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('SBATCH_ARG:--array=8-47%4',result.stdout)


if __name__ == "__main__":
    unittest.main()
