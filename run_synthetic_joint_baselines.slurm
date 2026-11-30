#!/bin/bash
# Four bias regimes x (one ungauged joint + two independent models) = 12 fits.
# Submit only after prepare_synthetic_joint_baselines succeeds.
#SBATCH --job-name=syn_joint_baselines
#SBATCH --account=euhpc_d35_089
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-11%4
#SBATCH --output=job_%A_%a_syn_joint_baselines.out
#SBATCH --error=job_%A_%a_syn_joint_baselines.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then module load python/3.11; fi
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
SOURCE_ROOT="${SOURCE_ROOT:?Set SOURCE_ROOT to the prepared controlled-bias campaign}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT to the prepared baseline campaign}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
TASK_TMP="$(mktemp -d /tmp/syn_joint_baseline.XXXXXX)"
trap 'rm -rf -- "${TASK_TMP}"' EXIT
export TMPDIR="${TASK_TMP}"
MODE="--run-task"
if [[ "${RESUME:-0}" == "1" ]]; then MODE="--resume-task"; fi
"${VENV_PATH}/bin/python" -u run_synthetic_joint_baselines.py \
    --source-root "${SOURCE_ROOT}" --output-root "${OUTPUT_ROOT}" \
    "${MODE}" "${SLURM_ARRAY_TASK_ID}"
