#!/bin/bash
# Four objectives x two controlled bias regimes = eight independent GPU fits.
# First prepare the controlled synthetic data and then this loss-ablation design.
#SBATCH --job-name=syn_loss_v1
#SBATCH --account=euhpc_d35_089
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-7%4
#SBATCH --output=job_%A_%a_syn_loss_v1.out
#SBATCH --error=job_%A_%a_syn_loss_v1.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then module load python/3.11; fi
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
SOURCE_ROOT="${SOURCE_ROOT:?Set SOURCE_ROOT to the prepared controlled-bias campaign}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT to the prepared loss-ablation campaign}"
source "${VENV_PATH}/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
TASK_TMP="$(mktemp -d /tmp/syn_loss_v1.XXXXXX)"
trap 'rm -rf -- "${TASK_TMP}"' EXIT
export TMPDIR="${TASK_TMP}"
MODE="--run-task"
if [[ "${RESUME:-0}" == "1" ]]; then MODE="--resume-task"; fi
"${VENV_PATH}/bin/python" -u run_synthetic_loss_ablation.py \
  --source-root "${SOURCE_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  "${MODE}" "${SLURM_ARRAY_TASK_ID}"
