#!/bin/bash
# CPU-only audit/preparation. This never authorizes or submits training.
# Submit from the repository root, where ./results already exists.
#SBATCH --job-name=riboai_campaign_prepare
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=results/job_%j_riboai_campaign_prepare.out
#SBATCH --error=results/job_%j_riboai_campaign_prepare.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
# No GPU resource is requested; hide any inherited visibility for preparation.
export CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR="${PWD}/results/.cache/matplotlib"
mkdir -p "${MPLCONFIGDIR}"

CAMPAIGN="${CAMPAIGN:-main}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-${PWD}/results/reproducibility_reference_campaign_${CAMPAIGN}_v2}"
CAMPAIGN_STAGE="${CAMPAIGN_STAGE:-prepare}"

case "${CAMPAIGN_STAGE}" in
    prepare)
        # The campaign uses the bounded support-constrained search. It does not
        # change seeds automatically, redraw splits, or launch training.
        COMMAND=(python -u run_reproducibility_reference_campaign.py
            --stage prepare --campaign "${CAMPAIGN}" --output-root "${CAMPAIGN_ROOT}"
            --panel-manifest "${PANEL_MANIFEST:-${PWD}/results/my_panels_a100_b32_20260906_114323/panel_manifest.json}"
            --ranking-table "${QUALITY_RANKING_TABLE:-${PWD}/Datasets/data/HEK_riboseq_profile_quality_rank.tsv}"
            --training-seeds "${TRAINING_SEEDS:-42,43,44}"
            --partition-seed "${PARTITION_SEED:-42}"
            --permutation-seeds "${PERMUTATION_SEEDS:-11001,11002,11003}"
            --reference-permutations "${REFERENCE_PERMUTATIONS:-3}"
            --analysis-seed "${ANALYSIS_SEED:-20260911}"
            --gpus inherit --dry-run)
        if [[ "${RESUME_PREPARATION:-0}" == 1 ]]; then
            COMMAND+=(--resume)
        fi
        if [[ "${NO_TEX:-0}" == 1 ]]; then
            COMMAND+=(--no-tex)
        fi
        ;;
    report)
        COMMAND=(python -u run_reproducibility_reference_campaign.py
            --stage report --output-root "${CAMPAIGN_ROOT}")
        ;;
    *)
        echo "CAMPAIGN_STAGE must be prepare or report; GPU training uses a separate launcher." >&2
        exit 2
        ;;
esac

echo "CPU campaign ${CAMPAIGN_STAGE}: ${CAMPAIGN_ROOT}"
srun --ntasks=1 "${COMMAND[@]}"
