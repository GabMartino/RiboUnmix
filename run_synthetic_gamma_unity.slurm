#!/bin/bash
# One fresh control per allocated GPU: task 0=N2, task 1=N10, C=2.
#SBATCH --job-name=synthetic_gamma_unity
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-1%2
#SBATCH --output=job_%A_%a_synthetic_gamma_unity.out
#SBATCH --error=job_%A_%a_synthetic_gamma_unity.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then
    module load python/3.11
fi
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
source "${VENV_PATH}/bin/activate"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/results/synthetic_gamma_unity_C2_seed42}"
ARM="${ARM:-unity}"
# Retain Slurm's CUDA_VISIBLE_DEVICES allocation; the child selects logical GPU 0.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
TASK_TMP="$(mktemp -d /tmp/syn_unity.XXXXXX)"
trap 'rm -rf -- "${TASK_TMP}"' EXIT
export TMPDIR="${TASK_TMP}" MPLCONFIGDIR="${TASK_TMP}/matplotlib"
mkdir -p "${MPLCONFIGDIR}"
MODE="--run"
if [[ "${DRY_RUN:-0}" == "1" ]]; then MODE="--dry-run"; fi
"${VENV_PATH}/bin/python" -u run_synthetic_gamma_unity.py \
    --output-root "${OUTPUT_ROOT}" --arm "${ARM}" \
    --task-index "${SLURM_ARRAY_TASK_ID:-0}" "${MODE}"
