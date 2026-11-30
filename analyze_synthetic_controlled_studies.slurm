#!/bin/bash
# CPU-only analysis of already fitted synthetic controlled-bias/loss tasks.
# ANALYSIS_MODE=audit inspects status without reading predictions or using a GPU.
# Full mode refuses any unfinished task; partial mode is explicitly preliminary.
#SBATCH --job-name=syn_controlled_analysis
#SBATCH --account=euhpc_d35_089
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=job_%j_syn_controlled_analysis.out
#SBATCH --error=job_%j_syn_controlled_analysis.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then module load python/3.11; fi
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
    echo "Python virtual environment not found: ${VENV_PATH}" >&2
    exit 2
fi
SOURCE_ROOT="${SOURCE_ROOT:?Set SOURCE_ROOT to the prepared controlled-bias campaign}"
ANALYSIS_MODE="${ANALYSIS_MODE:-audit}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
args=(--source-root "${SOURCE_ROOT}")
if [[ -n "${LOSS_ROOT:-}" ]]; then args+=(--loss-root "${LOSS_ROOT}"); fi
case "${ANALYSIS_MODE}" in
    audit) args+=(--audit-only) ;;
    partial) args+=(--allow-partial) ;;
    full) ;;
    *) echo "ANALYSIS_MODE must be audit, partial, or full" >&2; exit 2 ;;
esac
if [[ "${ANALYSIS_MODE}" != "audit" ]]; then
    OUTPUT_DIR="${OUTPUT_DIR:-${SOURCE_ROOT}/analysis_controlled_$(date +%Y%m%d_%H%M%S)}"
    args+=(--output-dir "${OUTPUT_DIR}")
fi
"${VENV_PATH}/bin/python" -u analyses/analyze_synthetic_controlled_studies.py "${args[@]}"
