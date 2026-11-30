#!/bin/bash
# Five fresh trainings, all seed 42; prepare once, then analyze available outputs.
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export PROJECT_DIR
cd "${PROJECT_DIR}"
MAX_CONCURRENT="${MAX_CONCURRENT:-2}"
if [[ ! "${MAX_CONCURRENT}" =~ ^[1-5]$ ]]; then
    echo 'MAX_CONCURRENT must be an integer from 1 to 5.' >&2
    exit 2
fi
WORKER="${PROJECT_DIR}/run_reference_weight_sensitivity_univie.slurm"
PREP_SUBMISSION="$(sbatch --parsable --gres=none --time=1-00:00:00 "${WORKER}" prepare)"
PREP_JOB="${PREP_SUBMISSION%%;*}"
TRAIN_SUBMISSION="$(sbatch --parsable --dependency="afterok:${PREP_JOB}" --kill-on-invalid-dep=yes --array="0-4%${MAX_CONCURRENT}" "${WORKER}" train)"
TRAIN_JOB="${TRAIN_SUBMISSION%%;*}"
ANALYSIS_SUBMISSION="$(sbatch --parsable --gres=none --time=04:00:00 --dependency="afterany:${TRAIN_JOB}" "${WORKER}" analyze)"
ANALYSIS_JOB="${ANALYSIS_SUBMISSION%%;*}"
echo "Preparation: ${PREP_JOB}; five seed-42 trainings: ${TRAIN_JOB}; partial-aware analysis: ${ANALYSIS_JOB}"
echo "Monitor: squeue -j ${PREP_JOB},${TRAIN_JOB},${ANALYSIS_JOB}"
