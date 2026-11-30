#!/bin/bash
# CPU-only matched test analysis. No checkpoint/model loading or training.
#SBATCH --job-name=syn_baseline_analysis
#SBATCH --account=euhpc_d35_089
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=job_%j_syn_baseline_analysis.out
#SBATCH --error=job_%j_syn_baseline_analysis.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then module load python/3.11; fi
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
SOURCE_ROOT="${SOURCE_ROOT:?Set SOURCE_ROOT to the controlled-bias campaign}"
BASELINE_ROOT="${BASELINE_ROOT:?Set BASELINE_ROOT to the prepared baseline campaign}"
ANALYSIS_MODE="${ANALYSIS_MODE:-audit}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
args=(--source-root "${SOURCE_ROOT}" --baseline-root "${BASELINE_ROOT}")
case "${ANALYSIS_MODE}" in
    audit) args+=(--audit-only) ;;
    partial) args+=(--allow-partial) ;;
    full) ;;
    *) echo "ANALYSIS_MODE must be audit, partial, or full" >&2; exit 2 ;;
esac
if [[ "${ANALYSIS_MODE}" != "audit" ]]; then
    OUTPUT_DIR="${OUTPUT_DIR:-${BASELINE_ROOT}/analysis_joint_$(date +%Y%m%d_%H%M%S)}"
    args+=(--output-dir "${OUTPUT_DIR}")
fi
"${VENV_PATH}/bin/python" -u analyses/analyze_synthetic_joint_baselines.py "${args[@]}"
