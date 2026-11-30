#!/bin/bash
# CPU-only post-hoc analysis of completed controlled-synthetic test exports.
# No model is trained or loaded. Submit with RUN_ROOT and ANALYSIS_MODE.
#SBATCH --job-name=syn_gamma_posthoc
#SBATCH --account=euhpc_d35_089
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=job_%j_syn_gamma_posthoc.out
#SBATCH --error=job_%j_syn_gamma_posthoc.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then module load python/3.11; fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
if [[ ! -f analyses/analyze_synthetic_correction_interventions.py ]]; then
    echo "Analysis script not found; PROJECT_DIR is not the deployed repository: ${PROJECT_DIR}" >&2
    exit 2
fi

VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
    echo "Python virtual environment not found: ${VENV_PATH}" >&2
    exit 2
fi
source "${VENV_PATH}/bin/activate"

RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT to the prepared controlled-bias campaign}"
ANALYSIS_MODE="${ANALYSIS_MODE:-dry_run}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

args=(--run-root "${RUN_ROOT}")
case "${ANALYSIS_MODE}" in
    dry_run)
        args+=(--dry-run)
        ;;
    no_bias)
        # Requires only the two fitted full-model jobs, array indices 0 and 1.
        args+=(--regimes no_bias --require-complete)
        ;;
    smoke_no_bias)
        args+=(--regimes no_bias --require-complete \
               --max-transcripts "${MAX_TRANSCRIPTS:-25}")
        ;;
    full)
        # Requires both full-model arms for all four bias regimes.
        args+=(--require-complete)
        ;;
    *)
        echo "ANALYSIS_MODE must be dry_run, smoke_no_bias, no_bias, or full" >&2
        exit 2
        ;;
esac
if [[ -n "${OUTPUT_DIR:-}" ]]; then
    args+=(--output-dir "${OUTPUT_DIR}")
fi

echo "Running ${ANALYSIS_MODE} correction intervention on ${RUN_ROOT}"
"${VENV_PATH}/bin/python" -u analyses/analyze_synthetic_correction_interventions.py \
    "${args[@]}"
