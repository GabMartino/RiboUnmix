#!/bin/bash
# Run submission/preflight where the UNIVIE Python module and venv are available.
# CPU resources match prepare_reproducibility_reference_campaign_univie.slurm.
# This consumes the prepared campaign; it never rebuilds its design.
# First run with --dry-run. --submit explicitly authorizes the selected GPU jobs.
# Submit from the repository with ./results already present.
#SBATCH --job-name=riboai_campaign_submit
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=results/job_%j_riboai_campaign_submit.out
#SBATCH --error=results/job_%j_riboai_campaign_submit.err

set -euo pipefail

# Require an explicit mode before invoking the environment or campaign adapter.
CAMPAIGN_SUBMISSION_MODE=''
for argument in "$@"; do
    case "$argument" in
        --dry-run|--submit)
            if [[ -n "$CAMPAIGN_SUBMISSION_MODE" ]]; then
                echo 'Specify exactly one of --dry-run or --submit.' >&2
                exit 2
            fi
            CAMPAIGN_SUBMISSION_MODE="$argument"
            ;;
    esac
done
if [[ -z "$CAMPAIGN_SUBMISSION_MODE" ]]; then
    echo 'Pass --campaign-root PATH --max-new-trainings COUNT and --dry-run or --submit.' >&2
    exit 2
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_DIR"
export PROJECT_DIR="$PWD"
# These defaults are copied from the working UNIVIE independent-panel launcher.
# Explicit overrides are still honored. Loading occurs once in the called wrapper
# before venv activation and is inherited by the model/analysis submissions.
export LOAD_PYTHON_MODULE="${LOAD_PYTHON_MODULE:-1}"
export PYTHON_MODULE="${PYTHON_MODULE:-python/3.11}"
export UNIVIE_VENV_PATH="${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}"

echo "Campaign submission/preflight host: $(hostname)"
echo "Controller Slurm job: ${SLURM_JOB_ID:-not allocated}"
echo "Mode: ${CAMPAIGN_SUBMISSION_MODE}"
echo "Python environment: ${UNIVIE_VENV_PATH}"

exec bash "$PROJECT_DIR/submit_reproducibility_reference_campaign_mapped_univie.sh" "$@"
