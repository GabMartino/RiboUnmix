#!/bin/bash
# University of Vienna launcher for score-weighted selection directionality.
#SBATCH --job-name=cumul_score_dir
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-54
#SBATCH --output=job_%A_%a_cumul_score_dir.out
#SBATCH --error=job_%A_%a_cumul_score_dir.err

set -euo pipefail

if [[ "${1:-}" == "--list-tasks" && "$#" == "1" ]]; then
    task_sizes=(2 2 5 5 10 10 20 20 40 40 80 80)
    task_directions=(best_first worst_first best_first worst_first best_first worst_first \
                     best_first worst_first best_first worst_first best_first worst_first)
    index=0
    for collection in "${!task_sizes[@]}"; do
        for policy in equal score_p1 score_p3 score_p5; do
            printf '%s\tN%s\t%s\t%s\n' \
                "${index}" "${task_sizes[$collection]}" "${task_directions[$collection]}" "${policy}"
            index=$((index + 1))
        done
    done
    printf '%s\tN114\tshared_full\tequal\n' "${index}"
    index=$((index + 1))
    for direction in best_first worst_first; do
        for policy in score_p1 score_p3 score_p5; do
            printf '%s\tN114\t%s\t%s\n' "${index}" "${direction}" "${policy}"
            index=$((index + 1))
        done
    done
    exit 0
elif [[ "$#" != "0" ]]; then
    echo "Use sbatch with environment settings, or bash $0 --list-tasks." >&2
    exit 2
fi

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || \
   [[ ! "${SLURM_ARRAY_TASK_ID}" =~ ^([0-9]|[1-4][0-9]|5[0-4])$ ]]; then
    echo "SLURM_ARRAY_TASK_ID must be an integer from 0 to 54." >&2
    exit 2
fi

module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

command=(
    python -u run_cumulative_selection_direction_quality_score.py
    --output-root "${SELECTION_DIRECTION_SCORE_ROOT:-${PWD}/results/cumulative_selection_direction_quality_score_directional_seed42}"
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

echo "Weighting -> best: pi proportional to score^(-p); worst: pi proportional to score^(p)"
srun --ntasks=1 "${command[@]}"
