#!/bin/bash
# Login-node submission wrapper; does not allocate a GPU if preflight fails.
set -euo pipefail

if [[ "$#" -ne 0 ]]; then
    echo "Configure CAMPAIGN_ROOT, approval variables, and MAX_NEW_TRAININGS through the environment; no positional arguments." >&2
    exit 2
fi

CAMPAIGN_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="${PROJECT_DIR:-${CAMPAIGN_SCRIPT_DIR}}"
cd "${PROJECT_DIR}"
PROJECT_DIR="${PWD}"

# Reuse the very same Python gate as the GPU job. A failure exits before sbatch.
bash "${PROJECT_DIR}/run_reproducibility_reference_campaign_univie.slurm" --check-only
START_TASK_INDEX="${START_TASK_INDEX:-0}"
MAX_CONCURRENT="${MAX_CONCURRENT:-4}"
if [[ ! "${START_TASK_INDEX}" =~ ^[0-9]+$ || ! "${MAX_CONCURRENT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "START_TASK_INDEX must be nonnegative and MAX_CONCURRENT positive." >&2
    exit 2
fi
if (( START_TASK_INDEX >= MAX_NEW_TRAININGS )); then
    echo "START_TASK_INDEX must be below the approved task cap." >&2
    exit 2
fi
mkdir -p results
sbatch --parsable --export=ALL --chdir="${PROJECT_DIR}" \
    --array="${START_TASK_INDEX}-$((MAX_NEW_TRAININGS - 1))%${MAX_CONCURRENT}" \
    "${PROJECT_DIR}/run_reproducibility_reference_campaign_univie.slurm"
