#!/bin/bash
# Stable array: seed42=0-20, seed43=21-41, seed44=42-62.
# Within each seed: N=2,5,10,20,40,80,114; equal,ranked,reverse per N.
# One element = one independent production model on one assigned GPU.
#SBATCH --job-name=exp8_qrank10_direction
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-20%4
#SBATCH --output=job_%A_%a_exp8_direction.out
#SBATCH --error=job_%A_%a_exp8_direction.err

set -euo pipefail

module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
PROJECT_DIR="$(pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

SOURCE_ROOT="${SOURCE_ROOT:-${PROJECT_DIR}/results/real_exp8_L_stability_quality_rank_10components/cumulative_qrank10components_p1.0_seed42}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/results/real_exp8_cumulative_qrank10_directionality}"
command=(python -u run_real_exp8_reference_directionality.py
    --source-root "${SOURCE_ROOT}" --output-root "${OUTPUT_ROOT}"
    --training-seeds 42,43,44 --sizes 2,5,10,20,40,80,114
    --task-index "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}")
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    command+=(--dry-run)
else
    command+=(--authorize-training --resume)
fi
# The worker freezes inputs automatically once, under a shared lock. No audit
# job, new partition search, CUDA remapping, torchrun, or second trainer.
srun --ntasks=1 "${command[@]}"
