#!/bin/bash
# Submit preparation once and the selected one-GPU array behind an afterok gate.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${PROJECT_DIR}"
export PROJECT_DIR

case "${1:-seed42}" in
    seed42)
        ARRAY_RANGE="0-11"
        ;;
    repeats)
        ARRAY_RANGE="12-35"
        ;;
    all)
        ARRAY_RANGE="0-35"
        ;;
    *)
        echo "Usage: $0 [seed42|repeats|all]" >&2
        exit 2
        ;;
esac

MAX_CONCURRENT="${MAX_CONCURRENT:-4}"
if [[ ! "${MAX_CONCURRENT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_CONCURRENT must be a positive integer." >&2
    exit 2
fi

PREPARATION_SUBMISSION="$(sbatch --parsable \
    "${PROJECT_DIR}/prepare_rank_balanced_reference_directionality_univie.slurm")"
PREPARATION_JOB_ID="${PREPARATION_SUBMISSION%%;*}"

TRAINING_SUBMISSION="$(sbatch --parsable \
    --dependency="afterok:${PREPARATION_JOB_ID}" \
    --kill-on-invalid-dep=yes \
    --array="${ARRAY_RANGE}%${MAX_CONCURRENT}" \
    "${PROJECT_DIR}/run_rank_balanced_reference_directionality_univie.slurm")"
TRAINING_JOB_ID="${TRAINING_SUBMISSION%%;*}"

echo "Preparation job: ${PREPARATION_JOB_ID}"
echo "Training array:  ${TRAINING_JOB_ID} (${ARRAY_RANGE}%${MAX_CONCURRENT})"
echo "Monitor: squeue -j ${PREPARATION_JOB_ID},${TRAINING_JOB_ID}"
