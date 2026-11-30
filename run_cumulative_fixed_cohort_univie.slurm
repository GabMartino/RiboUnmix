#!/bin/bash
#SBATCH --job-name=cumulative_fixed
#SBATCH --exclude=dgx1
#SBATCH --partition=p_csunivie_gres
#SBATCH --account=csunivie
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --output=job_%A_%a_cumulative_fixed.out
#SBATCH --error=job_%A_%a_cumulative_fixed.err
#SBATCH --array=0-34
set -euo pipefail
module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
srun python -u run_cumulative_fixed_cohort.py \
    --output-root "${FIXED_COHORT_ROOT:-${PWD}/results/cumulative_stability_fixed_cohort_seed42}" \
    --task-index "${SLURM_ARRAY_TASK_ID}"
