#!/usr/bin/env bash
# One GPU per jointly trained model. Default: 24 fits; adapt --array to the plan.
# Supply your cluster account/partition at submission; retain its GPU visibility.
#SBATCH --job-name=capture_fit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-23%2
#SBATCH --output=job_%A_%a_capture_fit.out
#SBATCH --error=job_%A_%a_capture_fit.err
set -Eeuo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
cd "${PROJECT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_PATH:-${PROJECT_DIR}/.venv}/bin/python}"
CAPTURE_RUN_ROOT="${CAPTURE_RUN_ROOT:?Prepare and set CAPTURE_RUN_ROOT before submission}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
"${PYTHON_BIN}" -u run_synthetic_capture_experiments.py \
    --output-root "${CAPTURE_RUN_ROOT}" --resume-task "${SLURM_ARRAY_TASK_ID:?Array task ID required}"
