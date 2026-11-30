#!/bin/bash
# CPU-only, one-time generation of the fixed transcript split and NB2 datasets.
# Submit this first; GPU jobs must wait for a successful preparation manifest.
#SBATCH --job-name=syn_bias_prepare
#SBATCH --account=euhpc_d35_089
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=job_%j_syn_bias_prepare.out
#SBATCH --error=job_%j_syn_bias_prepare.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then module load python/3.11; fi
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
source "${VENV_PATH}/bin/activate"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT to a new campaign directory}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
"${VENV_PATH}/bin/python" -u run_synthetic_controlled_bias.py \
  --output-root "${OUTPUT_ROOT}" --prepare
