#!/bin/bash
#SBATCH --job-name=four_score_dir
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --account=euhpc_d35_089
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-27
#SBATCH --output=job_%A_%a_four_score_dir.out
#SBATCH --error=job_%A_%a_four_score_dir.err

set -euo pipefail

if [[ "${1:-}" == "--list-tasks" && "$#" == "1" ]]; then
    PANEL_DESIGN="${PANEL_DESIGN:-balanced}"
    if [[ "${PANEL_DESIGN}" == "balanced" ]]; then
        panels=(panel_01 panel_02 panel_03 panel_04)
    elif [[ "${PANEL_DESIGN}" == "quality_strata" ]]; then
        panels=(q1_best q2_upper_middle q3_lower_middle q4_worst)
    else
        echo "PANEL_DESIGN must be balanced or quality_strata." >&2
        exit 2
    fi
    policies=(equal best_first_score_p1 worst_first_score_p1 best_first_score_p3 \
              worst_first_score_p3 best_first_score_p5 worst_first_score_p5)
    index=0
    for panel in "${panels[@]}"; do
        for policy in "${policies[@]}"; do
            printf '%s\t%s\t%s\n' "${index}" "${panel}" "${policy}"
            index=$((index + 1))
        done
    done
    exit 0
elif [[ "$#" != "0" ]]; then
    echo "Use sbatch with environment settings, or bash $0 --list-tasks." >&2
    exit 2
fi

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || ! [[ "${SLURM_ARRAY_TASK_ID}" =~ ^([0-9]|1[0-9]|2[0-7])$ ]]; then
    echo "SLURM_ARRAY_TASK_ID must be an integer from 0 to 27." >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" && "${DRY_RUN:-0}" != "1" ]]; then
    echo "Submit with sbatch; local inspection requires DRY_RUN=1." >&2
    exit 2
fi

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

if [[ ! -f "${FOUR_PANEL_SCORE_ROOT}/experiment_manifest.json" ]]; then
    echo "Prepared manifest missing: ${FOUR_PANEL_SCORE_ROOT}/experiment_manifest.json" >&2
    echo "Submit through submit_four_panel_quality_score_directionality_leonardo.sh." >&2
    exit 2
fi

cd "${PROJECT_DIR}"
source "${VENV_PATH}/bin/activate"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export RIBOUNMIX_PLOT_TEX=0
export PYTORCH_NVML_BASED_CUDA_CHECK=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export XDG_CACHE_HOME="${SCRATCH_DIR}/.cache"
export TORCH_HOME="${SCRATCH_DIR}/.cache/torch"
export HF_HOME="${SCRATCH_DIR}/.cache/huggingface"
mkdir -p "${XDG_CACHE_HOME}" "${TORCH_HOME}" "${HF_HOME}"

command=(
    "${PYTHON_BIN}" -u run_four_panel_quality_score_directionality.py
    --panel-design "${PANEL_DESIGN}"
    --output-root "${FOUR_PANEL_SCORE_ROOT}"
    --panels "${PANEL_ASSIGNMENT:-${PROJECT_DIR}/config/experiment_designs/panels_equal_seed42_20260906_114323.json}"
    --task-index "${SLURM_ARRAY_TASK_ID}"
)
if [[ -n "${RUNTIME_MAX_PAIR_ROWS:-}" ]]; then
    command+=(--max-pair-rows-per-forward "${RUNTIME_MAX_PAIR_ROWS}")
fi
if [[ -n "${RUNTIME_MAX_PADDED_TOKENS:-}" ]]; then
    command+=(--max-padded-codon-tokens-per-forward "${RUNTIME_MAX_PADDED_TOKENS}")
fi
case "${REQUIRE_RESUME_CHECKPOINT:-0}" in
    0) ;;
    1) command+=(--require-resume-checkpoint) ;;
    *) echo "REQUIRE_RESUME_CHECKPOINT must be 0 or 1." >&2; exit 2 ;;
esac
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    command+=(--dry-run)
fi

echo "Array task   -> ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID}"
echo "Panel design -> ${PANEL_DESIGN}"
echo "Output root  -> ${FOUR_PANEL_SCORE_ROOT}"
echo "Python       -> ${PYTHON_BIN}"
echo "Weighting    -> equal; best score^(-p); worst score^(p), p=1,3,5"
echo "Execution    -> pair rows=${RUNTIME_MAX_PAIR_ROWS:-frozen config}; padded tokens=${RUNTIME_MAX_PADDED_TOKENS:-frozen config}"
srun --ntasks=1 "${command[@]}"
