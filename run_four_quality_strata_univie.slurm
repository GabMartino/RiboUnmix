#!/bin/bash
#SBATCH --job-name=four_quality
#SBATCH --exclude=dgx1
#SBATCH --partition=p_csunivie_gres
#SBATCH --account=csunivie
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-7
#SBATCH --output=job_%A_%a_four_quality.out
#SBATCH --error=job_%A_%a_four_quality.err
set -euo pipefail
module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
srun python -u run_four_quality_strata.py \
    --output-root "${FOUR_QUALITY_ROOT:-${PWD}/results/four_quality_strata_seed42}" \
    --task-index "${SLURM_ARRAY_TASK_ID}"
