#!/bin/bash
#SBATCH --job-name=four_score_prep
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --account=euhpc_d35_089
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=job_%j_four_score_prep.out
#SBATCH --error=job_%j_four_score_prep.err

set -euo pipefail

PANEL_DESIGN="${PANEL_DESIGN:-balanced}"
case "${PANEL_DESIGN}" in
    balanced|quality_strata) ;;
    *) echo "PANEL_DESIGN must be balanced or quality_strata." >&2; exit 2 ;;
esac

if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then
    module load python/3.11
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PROJECT_DIR="$(cd "${PROJECT_DIR}" && pwd)"

# The submission wrapper exports the exact environment used by every job.
# Keep a deterministic fallback for direct sbatch use, preferring Leonardo's
# populated project environment over a possibly incomplete repository .venv.
if [[ -z "${VENV_PATH:-}" ]]; then
    VENV_PATH="${PROJECT_DIR}/../venvs/queuing_ribo_venv"
fi
REQUESTED_VENV_PATH="${VENV_PATH}"
VENV_PATH="$(cd "${REQUESTED_VENV_PATH}" 2>/dev/null && pwd)" || {
    echo "Python virtual environment does not exist: ${REQUESTED_VENV_PATH}" >&2
    exit 2
}
if [[ ! -f "${VENV_PATH}/bin/activate" || ! -x "${VENV_PATH}/bin/python" ]]; then
    echo "Python virtual environment not usable: ${VENV_PATH}" >&2
    exit 2
fi
PYTHON_BIN="${VENV_PATH}/bin/python"
if ! "${PYTHON_BIN}" -c \
    'import numpy, pandas, yaml, pyarrow, torch, lightning' >/dev/null; then
    echo "The selected environment is missing a required scientific dependency." >&2
    echo "Selected Python: ${PYTHON_BIN}" >&2
    echo "Set VENV_PATH to the environment used by the cumulative experiment." >&2
    exit 2
fi

WORK_DIR="${WORK:-/leonardo_work/${SLURM_JOB_ACCOUNT:-euhpc_d35_089}/${USER}}"
SCRATCH_DIR="${SCRATCH:-${CINECA_SCRATCH:-/leonardo_scratch/large/userexternal/${USER}}}"
if [[ -z "${FOUR_PANEL_SCORE_ROOT:-}" ]]; then
    if [[ "${PANEL_DESIGN}" == "balanced" ]]; then
        FOUR_PANEL_SCORE_ROOT="${WORK_DIR}/riboai_runs/four_panel_quality_score_directional_balanced_seed42"
    else
        FOUR_PANEL_SCORE_ROOT="${WORK_DIR}/riboai_runs/four_panel_quality_score_directional_strata_seed42"
    fi
fi

cd "${PROJECT_DIR}"
source "${VENV_PATH}/bin/activate"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export RIBOUNMIX_PLOT_TEX=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export XDG_CACHE_HOME="${SCRATCH_DIR}/.cache"
export TORCH_HOME="${SCRATCH_DIR}/.cache/torch"
export HF_HOME="${SCRATCH_DIR}/.cache/huggingface"
mkdir -p "${FOUR_PANEL_SCORE_ROOT}" "${XDG_CACHE_HOME}" "${TORCH_HOME}" "${HF_HOME}"

echo "Panel design -> ${PANEL_DESIGN}"
echo "Output root  -> ${FOUR_PANEL_SCORE_ROOT}"
echo "Python       -> ${PYTHON_BIN}"

srun --ntasks=1 "${PYTHON_BIN}" -u run_four_panel_quality_score_directionality.py \
    --panel-design "${PANEL_DESIGN}" \
    --output-root "${FOUR_PANEL_SCORE_ROOT}" \
    --panels "${PANEL_ASSIGNMENT:-${PROJECT_DIR}/config/experiment_designs/panels_equal_seed42_20260906_114323.json}" \
    --prepare-only
