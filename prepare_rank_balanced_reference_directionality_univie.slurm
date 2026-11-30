#!/bin/bash
# CPU-only preparation of the ten-component rank-balanced direction experiment.
# This job creates the partition/configurations but cannot launch training.
#SBATCH --job-name=rankbal10_prepare
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=job_%j_rankbal10_prepare.out
#SBATCH --error=job_%j_rankbal10_prepare.err

set -euo pipefail

module load python/3.11
VENV_PATH="${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}"
source "${VENV_PATH}/bin/activate"

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PROJECT_DIR="$(cd "${PROJECT_DIR}" && pwd)"
cd "${PROJECT_DIR}"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0

DESIGN_ROOT="${DESIGN_ROOT:-${PROJECT_DIR}/results/four_panel_rank_balanced_qrank10_directionality_seed42}"
AUDIT_ROOT="${AUDIT_ROOT:-${DESIGN_ROOT}/partition_audit_qrank10_v2}"
PREPARED_ROOT="${PREPARED_ROOT:-${AUDIT_ROOT}/global_rank_balanced_partition_v2}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${DESIGN_ROOT}/equal_ranked_reverse_qrank10}"
RANKING_TABLE="${RANKING_TABLE:-${PROJECT_DIR}/Datasets/data/HEK_riboseq_profile_quality_rank_components.tsv}"
TRAINING_SEEDS="${TRAINING_SEEDS:-42,43,44}"
REFERENCE_DESIGN_MANIFEST="${REFERENCE_DESIGN_MANIFEST:-${PROJECT_DIR}/config/experiment_designs/panels_equal_seed42_20260906_114323.json}"
SOURCE_DESIGN_PARENT="${SOURCE_DESIGN_PARENT:-${DESIGN_ROOT}/source_design}"
SOURCE_DESIGN_RUN_ID="${SOURCE_DESIGN_RUN_ID:-equal_panel_design_seed42_v1}"
SOURCE_DESIGN_ROOT="${SOURCE_DESIGN_PARENT}/${SOURCE_DESIGN_RUN_ID}"

# The audit needs the original observed-QC summaries, frozen split, resolved
# panel configs and training-only w_dt references.  Those are design metadata,
# not checkpoints or predictions.  If an explicit historical panel manifest is
# not supplied, reproduce this metadata from the production constructor and
# verify its logical identity against the compact reference shipped with code.
if [[ -n "${PANEL_MANIFEST:-}" ]]; then
    if [[ ! -f "${PANEL_MANIFEST}" ]]; then
        echo "Explicit PANEL_MANIFEST does not exist: ${PANEL_MANIFEST}" >&2
        exit 2
    fi
    SOURCE_DESIGN_ROOT="$(cd "$(dirname "${PANEL_MANIFEST}")" && pwd)"
    PANEL_MANIFEST="${SOURCE_DESIGN_ROOT}/$(basename "${PANEL_MANIFEST}")"
else
    PANEL_MANIFEST="${SOURCE_DESIGN_ROOT}/panel_manifest.json"
    if [[ ! -f "${PANEL_MANIFEST}" ]]; then
        if [[ -e "${SOURCE_DESIGN_ROOT}" ]]; then
            echo "Incomplete source-design root exists: ${SOURCE_DESIGN_ROOT}" >&2
            echo "Inspect it; then choose a new SOURCE_DESIGN_RUN_ID. Nothing was overwritten." >&2
            exit 2
        fi
        mkdir -p "${SOURCE_DESIGN_PARENT}"
        echo "Historical results metadata is not required."
        echo "Reconstructing the frozen equal-panel design at: ${SOURCE_DESIGN_ROOT}"
        srun --ntasks=1 python -u run_real_independent_panel_convergence.py \
            --prepare-only \
            --seed 42 \
            --num-panels 4 \
            --gpus 0 \
            --output-root "${SOURCE_DESIGN_PARENT}" \
            --run-id "${SOURCE_DESIGN_RUN_ID}" \
            --config "${PROJECT_DIR}/config/config_ribounmix_multidataset.yaml" \
            --dataset-config "${PROJECT_DIR}/config/dataset_config/weighted_hek_riboseq_codon_replicas.yaml" \
            --python-executable "${VENV_PATH}/bin/python" \
            --batch-size 32 \
            --num-workers 4 \
            --predict-num-workers 0 \
            --max-pair-rows-per-forward 512 \
            --max-padded-codon-tokens-per-forward 256000 \
            --reference-chunk-size 16 \
            --log-every-n-steps 25
    fi
fi

if [[ ! -f "${REFERENCE_DESIGN_MANIFEST}" ]]; then
    echo "Portable historical design identity is missing: ${REFERENCE_DESIGN_MANIFEST}" >&2
    exit 2
fi

python - "${SOURCE_DESIGN_ROOT}" "${REFERENCE_DESIGN_MANIFEST}" <<'PY'
import json
from pathlib import Path
import sys

from run_real_panels_qrank10_matched import validate_historical_design

design_root = Path(sys.argv[1]).resolve()
reference_path = Path(sys.argv[2]).resolve()
reference = json.loads(reference_path.read_text())
validate_historical_design(design_root, reference)
print(f"Verified historical panel/split identity: {design_root}", flush=True)
PY

if [[ -f "${PREPARED_ROOT}/rerun_plan.json" ]]; then
    # A plan is written before preparation finishes. Resume the saved final
    # audit when needed; only a validated frozen_execution.json is completion.
    srun --ntasks=1 python -u analyses/audit_four_panel_reference_quality.py \
        --resume-preparation "${PREPARED_ROOT}" \
        --gpus inherit
else
    if [[ -e "${AUDIT_ROOT}" ]]; then
        echo "Incomplete audit root exists: ${AUDIT_ROOT}" >&2
        echo "Inspect it; then choose a new AUDIT_ROOT. Nothing was overwritten." >&2
        exit 2
    fi
    srun --ntasks=1 python -u analyses/audit_four_panel_reference_quality.py \
        --mode prepare-rank-balanced \
        --panel-manifest "${PANEL_MANIFEST}" \
        --ranking-table "${RANKING_TABLE}" \
        --output-root "${AUDIT_ROOT}" \
        --partition-seed 42 \
        --training-seed 42 \
        --gpus inherit \
        --dry-run \
        --require-validation-support \
        --no-tex
fi

srun --ntasks=1 python -u prepare_rank_balanced_reference_directionality.py \
    --prepared-root "${PREPARED_ROOT}" \
    --output-root "${EXPERIMENT_ROOT}" \
    --training-seeds "${TRAINING_SEEDS}" \
    --prepare-only

echo "Prepared only; no GPU training was launched."
echo "Verified source design: ${SOURCE_DESIGN_ROOT}"
echo "Partition audit: ${AUDIT_ROOT}"
echo "Experiment root: ${EXPERIMENT_ROOT}"
echo "Task table: ${EXPERIMENT_ROOT}/task_matrix.csv"
