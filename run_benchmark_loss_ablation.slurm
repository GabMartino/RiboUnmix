#!/bin/bash
# Leonardo: one array element runs one independent model on one GPU.
# Default (seed 42): 4 arms x 4 datasets = 16 tasks.
#SBATCH --job-name=benchmark_loss_ablation
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-15%4
#SBATCH --output=job_%A_%a_benchmark_loss_ablation.out
#SBATCH --error=job_%A_%a_benchmark_loss_ablation.err

set -euo pipefail

if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then
    module load python/3.11
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PROJECT_DIR="$(cd "${PROJECT_DIR}" && pwd)"
if [[ -z "${VENV_PATH:-}" ]]; then
    if [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
        VENV_PATH="${PROJECT_DIR}/.venv"
    else
        VENV_PATH="${PROJECT_DIR}/../venvs/queuing_ribo_venv"
    fi
fi

if [[ ! -f "${PROJECT_DIR}/run_benchmark_loss_ablation.py" ]]; then
    echo "PROJECT_DIR is not the RiboUnmix repository: ${PROJECT_DIR}" >&2
    exit 2
fi
if [[ ! -f "${VENV_PATH}/bin/activate" || ! -x "${VENV_PATH}/bin/python" ]]; then
    echo "Python virtual environment is not usable: ${VENV_PATH}" >&2
    echo "Set VENV_PATH to the populated Leonardo RiboUnmix environment." >&2
    exit 2
fi
VENV_PATH="$(cd "${VENV_PATH}" && pwd)"

source "${VENV_PATH}/bin/activate"
PYTHON_BIN="${VENV_PATH}/bin/python"
cd "${PROJECT_DIR}"

# Fail before constructing a training attempt if the selected environment is
# only a bare venv. The worker and the production child both use PYTHON_BIN.
if ! "${PYTHON_BIN}" - <<'PY'
import hydra
import lightning
import omegaconf
import pandas
import pyarrow
import torch
import yaml

print(f"Environment import check: hydra={hydra.__version__}, torch={torch.__version__}")
PY
then
    echo "The selected environment lacks one or more production dependencies." >&2
    echo "Repair it once with:" >&2
    echo "  PROJECT_DIR=${PROJECT_DIR} VENV_PATH=${VENV_PATH} sbatch slurm_python_install_new_packages.slurm" >&2
    exit 2
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "No scheduler-assigned GPU is visible." >&2
    exit 2
fi

export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

TRAINING_SEEDS="${TRAINING_SEEDS:-42}"
WORK_ROOT="${WORK:-/leonardo_work/${SLURM_JOB_ACCOUNT}/${USER}}"
ABLATION_OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/riboai_benchmarking_experiments/loss_ablation}"
mkdir -p "${ABLATION_OUTPUT_ROOT}"

echo "Project             -> ${PROJECT_DIR}"
echo "Python environment  -> ${VENV_PATH}"
echo "Python executable   -> ${PYTHON_BIN}"
echo "Output root         -> ${ABLATION_OUTPUT_ROOT}"
echo "CUDA_VISIBLE_DEVICES-> ${CUDA_VISIBLE_DEVICES}"

srun --ntasks=1 "${PYTHON_BIN}" -u run_benchmark_loss_ablation.py \
    --task-index "${SLURM_ARRAY_TASK_ID:?Submit this file as a SLURM array}" \
    --training-seeds "${TRAINING_SEEDS}" \
    --output-root "${ABLATION_OUTPUT_ROOT}" \
    --num-workers "${NUM_WORKERS:-8}" \
    --predict-num-workers "${PREDICT_NUM_WORKERS:-0}" \
    --python-executable "${PYTHON_BIN}" \
    --require-single-visible-gpu
