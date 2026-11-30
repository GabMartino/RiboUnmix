"""Static contract checks for the one-panel-per-GPU UNIVIE array."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "run_real_independent_panel_convergence_quality_rank_univie.slurm"


class UnivieQualityRankArrayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SCRIPT.read_text()

    def test_scheduler_contract_is_four_independent_single_gpu_tasks(self):
        self.assertIn("#SBATCH --array=0-3%4", self.text)
        self.assertIn("#SBATCH --gres=gpu:1", self.text)
        self.assertNotIn("#SBATCH --gres=gpu:2", self.text)
        self.assertIn('TASK_INDEX="${SLURM_ARRAY_TASK_ID:', self.text)
        self.assertIn('srun --ntasks=1 bash "${PANEL_LAUNCH}"', self.text)

    def test_whole_orchestrator_is_preparation_only(self):
        launcher = "run_real_independent_panel_convergence_quality_rank.py"
        self.assertEqual(self.text.count(f"python -u {launcher}"), 1)
        preparation = re.search(
            rf"python -u {re.escape(launcher)}(?P<command>.*?)\n\s*fi",
            self.text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(preparation)
        self.assertIn("--prepare-only", preparation.group("command"))

    def test_frozen_ten_component_ranking_is_explicit(self):
        self.assertIn("HEK_riboseq_profile_quality_rank_components.tsv", self.text)
        self.assertIn("EXPECTED_RANK_COMPONENTS=\"${EXPECTED_RANK_COMPONENTS:-10}\"", self.text)
        self.assertIn(
            "5811cadf68c56740e83b232b2990299d527630326205db9cba8bc7024d3cf1f8",
            self.text,
        )

    def test_embedded_python_blocks_are_syntactically_valid(self):
        blocks = re.findall(r"<<'PY'\n(.*?)\nPY", self.text, flags=re.DOTALL)
        self.assertGreaterEqual(len(blocks), 5)
        for index, block in enumerate(blocks):
            compile(block, f"embedded_python_{index}.py", "exec")


if __name__ == "__main__":
    unittest.main()
