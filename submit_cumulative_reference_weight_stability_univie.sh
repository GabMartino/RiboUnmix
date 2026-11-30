#!/bin/bash
# Compatibility shortcut: submit the single 35-task array.
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export PROJECT_DIR
cd "${PROJECT_DIR}"
# No array throttle by default; MAX_CONCURRENT can explicitly request one.
exec sbatch --array="0-34${MAX_CONCURRENT:+%${MAX_CONCURRENT}}" run_cumulative_reference_weight_stability_univie.slurm
