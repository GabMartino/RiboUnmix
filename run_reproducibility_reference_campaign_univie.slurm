#!/bin/bash
# One independent production model per one-GPU array element.
# Prefer submit_reproducibility_reference_campaign_univie.sh: it checks readiness
# on the login node BEFORE submitting this one-GPU job.
#SBATCH --job-name=riboai_campaign
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-7%4
#SBATCH --output=results/job_%A_%a_riboai_campaign.out
#SBATCH --error=results/job_%A_%a_riboai_campaign.err

set -euo pipefail

if [[ "$#" -gt 1 || ( "$#" == 1 && "$1" != --check-only ) ]]; then
    echo "Usage: bash $0 [--check-only]" >&2
    exit 2
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
# Do not set CUDA_VISIBLE_DEVICES: keep Slurm's numeric/UUID/MIG visibility intact.
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-${PWD}/results/reproducibility_reference_campaign_main_v2}"
COMMAND=(python -u run_reproducibility_reference_campaign.py
    --stage run --output-root "${CAMPAIGN_ROOT}" --gpus inherit)
if [[ -n "${SLURM_ARRAY_TASK_ID:-${TASK_INDEX:-}}" ]]; then
    COMMAND+=(--task-index "${SLURM_ARRAY_TASK_ID:-${TASK_INDEX}}")
elif [[ "${1:-}" != --check-only ]]; then
    echo "Select one task using a Slurm array or TASK_INDEX; do not repeat the entire campaign per GPU." >&2
    exit 2
fi

# Approval and the total task cap must come from the user, not from this script.
# The existing Python gate validates them and rejects failed prerequisites first.
if [[ -n "${APPROVED_PLAN_HASH:-}" ]]; then
    COMMAND+=(--approved-plan-hash "${APPROVED_PLAN_HASH}")
fi
if [[ -n "${APPROVED_PARTITION_MANIFEST:-}" ]]; then
    COMMAND+=(--approved-partition-manifest "${APPROVED_PARTITION_MANIFEST}")
fi
if [[ -n "${MAX_NEW_TRAININGS:-}" ]]; then
    COMMAND+=(--max-new-trainings "${MAX_NEW_TRAININGS}")
fi
if [[ "${AUTHORIZE_TRAINING:-0}" == 1 ]]; then
    COMMAND+=(--authorize-training)
fi
if [[ "${RESUME_CAMPAIGN:-0}" == 1 ]]; then
    COMMAND+=(--resume)
fi

if [[ "${1:-}" == --check-only ]]; then
    # CPU-only, non-mutating preflight: no srun, sbatch, or model training.
    "${COMMAND[@]}" --dry-run
    exit 0
fi

# Check again on the allocated node. Approval cannot bypass failed prerequisites
# or changes to the frozen code, configuration, data, or environment.
"${COMMAND[@]}" --dry-run

export MPLCONFIGDIR="${PWD}/results/.cache/matplotlib"
mkdir -p "${MPLCONFIGDIR}"
srun --ntasks=1 "${COMMAND[@]}"
