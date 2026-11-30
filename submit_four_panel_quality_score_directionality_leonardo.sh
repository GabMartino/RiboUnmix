#!/bin/bash
set -euo pipefail

PANEL_DESIGN="${1:-balanced}"
case "${PANEL_DESIGN}" in
    balanced|quality_strata) ;;
    *) echo "Usage: bash $0 [balanced|quality_strata]" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-${SCRIPT_DIR}}"
PROJECT_DIR="$(cd "${PROJECT_DIR}" && pwd)"

if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then
    module load python/3.11
fi

# Use the same populated Leonardo environment for preparation and all GPU jobs.
# An activated shell environment is deliberately not inferred from VIRTUAL_ENV:
# it may be an incomplete checkout-local .venv.
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/../venvs/queuing_ribo_venv}"
REQUESTED_VENV_PATH="${VENV_PATH}"
VENV_PATH="$(cd "${REQUESTED_VENV_PATH}" 2>/dev/null && pwd)" || {
    echo "Python virtual environment does not exist: ${REQUESTED_VENV_PATH}" >&2
    echo "Set VENV_PATH to the environment used by the cumulative experiment." >&2
    exit 2
}
PYTHON_BIN="${VENV_PATH}/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    exit 2
fi
if ! "${PYTHON_BIN}" -c \
    'import numpy, pandas, yaml, pyarrow, torch, lightning' >/dev/null; then
    echo "The selected environment is incomplete: ${VENV_PATH}" >&2
    echo "It must import numpy, pandas, yaml, pyarrow, torch, and lightning." >&2
    exit 2
fi

WORK_DIR="${WORK:-/leonardo_work/euhpc_d35_089/${USER}}"
if [[ -z "${FOUR_PANEL_SCORE_ROOT:-}" ]]; then
    if [[ "${PANEL_DESIGN}" == "balanced" ]]; then
        FOUR_PANEL_SCORE_ROOT="${WORK_DIR}/riboai_runs/four_panel_quality_score_directional_balanced_seed42"
    else
        FOUR_PANEL_SCORE_ROOT="${WORK_DIR}/riboai_runs/four_panel_quality_score_directional_strata_seed42"
    fi
fi

export_spec="ALL,PROJECT_DIR=${PROJECT_DIR},VENV_PATH=${VENV_PATH},PANEL_DESIGN=${PANEL_DESIGN},FOUR_PANEL_SCORE_ROOT=${FOUR_PANEL_SCORE_ROOT}"
prepare_job="$(sbatch --parsable --export="${export_spec}" \
    "${SCRIPT_DIR}/prepare_four_panel_quality_score_directionality_leonardo.slurm")"
prepare_id="${prepare_job%%;*}"
array_job="$(sbatch --parsable --dependency="afterok:${prepare_id}" --export="${export_spec}" \
    "${SCRIPT_DIR}/run_four_panel_quality_score_directionality_leonardo.slurm")"

echo "Preparation job: ${prepare_job}"
echo "GPU array job:   ${array_job} (starts after successful preparation)"
echo "Panel design:    ${PANEL_DESIGN}"
echo "Output root:     ${FOUR_PANEL_SCORE_ROOT}"
echo "Python:          ${PYTHON_BIN}"
