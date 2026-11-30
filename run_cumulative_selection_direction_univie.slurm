#!/bin/bash
#SBATCH --job-name=cumul_select_dir
#SBATCH --exclude=dgx1
#SBATCH --partition=p_csunivie_gres
#SBATCH --account=csunivie
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-25
#SBATCH --output=job_%A_%a_cumul_select_dir.out
#SBATCH --error=job_%A_%a_cumul_select_dir.err
set -euo pipefail
module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
srun python -u run_cumulative_selection_direction.py \
    --output-root "${SELECTION_DIRECTION_ROOT:-${PWD}/results/cumulative_selection_direction_seed42}" \
    --task-index "${SLURM_ARRAY_TASK_ID}"
