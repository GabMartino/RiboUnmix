#!/bin/bash
# CPU-only pre-training audit of prepared count RNG streams and NB2 residuals.
#SBATCH --job-name=syn_rng_audit
#SBATCH --account=euhpc_d35_089
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=job_%j_syn_rng_audit.out
#SBATCH --error=job_%j_syn_rng_audit.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then module load python/3.11; fi
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT to the prepared controlled-bias campaign}"
if [[ ! -f "${RUN_ROOT}/experiment_manifest.json" ]]; then
    echo "No prepared controlled campaign at RUN_ROOT=${RUN_ROOT}" >&2
    echo "Use the exact OUTPUT_ROOT printed by the successful syn_bias_prepare job." >&2
    exit 2
fi
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/rng_audit_$(date +%Y%m%d_%H%M%S)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--run-root "${RUN_ROOT}" --output-dir "${OUTPUT_DIR}")
if [[ -n "${MAX_TRANSCRIPTS:-}" ]]; then args+=(--max-transcripts "${MAX_TRANSCRIPTS}"); fi
"${VENV_PATH}/bin/python" -u analyses/audit_synthetic_controlled_rng.py "${args[@]}"
