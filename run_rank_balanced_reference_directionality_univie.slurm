#!/bin/bash
# One array element -> one arm/panel/seed model -> one scheduler-assigned GPU.
# Default mapping: seed 42 indices 0-11, seed 43 indices 12-23,
# seed 44 indices 24-35. At most four independent models run concurrently.
#SBATCH --job-name=rankbal10_direction
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-35%4
#SBATCH --output=job_%A_%a_rankbal10_direction.out
#SBATCH --error=job_%A_%a_rankbal10_direction.err

set -euo pipefail

module load python/3.11
VENV_PATH="${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}"
source "${VENV_PATH}/bin/activate"

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PROJECT_DIR="$(cd "${PROJECT_DIR}" && pwd)"
cd "${PROJECT_DIR}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

DESIGN_ROOT="${DESIGN_ROOT:-${PROJECT_DIR}/results/four_panel_rank_balanced_qrank10_directionality_seed42}"
AUDIT_ROOT="${AUDIT_ROOT:-${DESIGN_ROOT}/partition_audit_qrank10_v2}"
PREPARED_ROOT="${PREPARED_ROOT:-${AUDIT_ROOT}/global_rank_balanced_partition_v2}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${DESIGN_ROOT}/equal_ranked_reverse_qrank10}"
TRAINING_SEEDS="${TRAINING_SEEDS:-42,43,44}"

if [[ ! -f "${EXPERIMENT_ROOT}/experiment_manifest.json" ]]; then
    echo "Experiment is not prepared: ${EXPERIMENT_ROOT}" >&2
    echo "First submit prepare_rank_balanced_reference_directionality_univie.slurm" >&2
    exit 2
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "No scheduler-assigned GPU is visible." >&2
    exit 2
fi

echo "Task index: ${SLURM_ARRAY_TASK_ID}; scheduler CUDA visibility: ${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader

srun --ntasks=1 python -u prepare_rank_balanced_reference_directionality.py \
    --prepared-root "${PREPARED_ROOT}" \
    --output-root "${EXPERIMENT_ROOT}" \
    --training-seeds "${TRAINING_SEEDS}" \
    --task-index "${SLURM_ARRAY_TASK_ID}" \
    --authorize-training
