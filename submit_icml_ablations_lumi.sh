#!/bin/bash
set -euo pipefail

# Submit ICML Comprehensive Ablation Suite on LUMI-G across EVERY case:
#   - CAMPAIGNS=balanced,mixed_depth,replica_imbalance (default: all three!)
#   - ABLA_GROUP=all | tau | beta_fixed | beta_learned | alpha | scale_loss
#
# Examples:
#   1) Run EVERY ablation across ALL 3 designs (balanced + mixed_depth + replica_imbalance):
#        ./submit_icml_ablations_lumi.sh
#   2) Run only the tau gauge sweep across all 3 designs:
#        ABLA_GROUP=tau ./submit_icml_ablations_lumi.sh
#   3) Run only balanced ablations (all groups):
#        CAMPAIGNS=balanced ./submit_icml_ablations_lumi.sh
#   4) Dry run check:
#        DRY_RUN=1 ./submit_icml_ablations_lumi.sh

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${PROJECT_DIR}"

SLURM_SCRIPT="${SLURM_SCRIPT:-run_icml_ablations_lumi.slurm}"
SCRATCH_BASE="${SCRATCH_BASE:-/pfs/lustrep1/scratch/project_465003516/${USER:-user}}"
PARTITION="${PARTITION:-standard-g}"
PREPARE_PARTITION="${PREPARE_PARTITION:-small-g}"
ACCOUNT="${ACCOUNT:-project_465003516}"
PREPARE_TIME="${PREPARE_TIME:-02:00:00}"
TRAIN_TIME="${TRAIN_TIME:-12:00:00}"
ANALYZE_TIME="${ANALYZE_TIME:-01:30:00}"

CAMPAIGNS="${CAMPAIGNS:-balanced,mixed_depth,replica_imbalance}"
ABLA_GROUP="${ABLA_GROUP:-all}"
SEED="${SEED:-42}"
PANELS="${PANELS:-}"
DEPTHS="${DEPTHS:-}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p slurm_logs

ANCHOR_ARMS="predicted_unity,predicted_gamma_equal,predicted_gamma_score,pool_equal,pool_score"
TAU_ARMS="predicted_gamma_equal_tau_geom,predicted_gamma_equal_tau0p5,predicted_gamma_equal_tau1,predicted_gamma_equal_tau3,predicted_gamma_equal_tau5,predicted_gamma_score_tau_geom,predicted_gamma_score_tau0p5,predicted_gamma_score_tau1,predicted_gamma_score_tau3,predicted_gamma_score_tau5"
BETA_FIXED_ARMS="predicted_gamma_equal_beta0p2,predicted_gamma_equal_beta0p4,predicted_gamma_equal_beta0p6,predicted_gamma_equal_beta0p8,predicted_gamma_equal_beta1p0,predicted_gamma_score_beta0p2,predicted_gamma_score_beta0p4,predicted_gamma_score_beta0p6,predicted_gamma_score_beta0p8,predicted_gamma_score_beta1p0"
BETA_LEARNED_ARMS="predicted_gamma_equal_learned_alpha,predicted_gamma_equal_learned_alpha_beta0p2,predicted_gamma_equal_learned_alpha_beta0p4,predicted_gamma_equal_learned_alpha_beta0p6,predicted_gamma_equal_learned_alpha_beta0p8,predicted_gamma_equal_learned_alpha_beta1p0,predicted_gamma_score_learned_alpha,predicted_gamma_score_learned_alpha_beta0p2,predicted_gamma_score_learned_alpha_beta0p4,predicted_gamma_score_learned_alpha_beta0p6,predicted_gamma_score_learned_alpha_beta0p8,predicted_gamma_score_learned_alpha_beta1p0"
ALPHA_ARMS="predicted_gamma_equal_alpha0p02,predicted_gamma_equal_alpha0p05,predicted_gamma_equal_alpha0p25,predicted_gamma_equal_alpha0p50,predicted_gamma_score_alpha0p02,predicted_gamma_score_alpha0p05,predicted_gamma_score_alpha0p25,predicted_gamma_score_alpha0p50"
SCALE_LOSS_ARMS="normalized_gamma_equal,normalized_gamma_score,profiled_gamma_equal,profiled_gamma_score,predicted_gamma_equal_composite_pcc,predicted_gamma_score_composite_pcc"

IFS=',' read -r -a CAMP_ARR <<< "${CAMPAIGNS}"

for CAMP in "${CAMP_ARR[@]}"; do
    EXTRA_IMB=""
    case "${CAMP}" in
        balanced)
            RUNNER="run_ribounmix_tasep_quality.py"
            DESIGN="config/experiment_designs/icml_ablations_balanced_full.yaml"
            CAPTURE_ROOT="Datasets/Synthetic_realistic_tasep_capture_data"
            N_ALL_ARMS=51
            ;;
        mixed_depth)
            RUNNER="run_ribounmix_mixed_depth_quality.py"
            DESIGN="config/experiment_designs/icml_ablations_mixed_depth_full.yaml"
            CAPTURE_ROOT="Datasets/Synthetic_realistic_tasep_capture_data"
            N_ALL_ARMS=51
            ;;
        replica_imbalance)
            RUNNER="run_ribounmix_tasep_quality.py"
            DESIGN="config/experiment_designs/icml_ablations_replica_imbalance_full.yaml"
            CAPTURE_ROOT="Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data"
            EXTRA_IMB=",predicted_gamma_equal_learned_alpha_offset,predicted_gamma_score_learned_alpha_offset"
            N_ALL_ARMS=53
            ;;
        *)
            echo "ERROR: Unknown campaign '${CAMP}'" >&2
            exit 1
            ;;
    esac

    case "${ABLA_GROUP}" in
        all)          ACTIVE_ARMS="" ;;
        tau)          ACTIVE_ARMS="${ANCHOR_ARMS},${TAU_ARMS}" ;;
        beta_fixed)   ACTIVE_ARMS="${ANCHOR_ARMS},${BETA_FIXED_ARMS}" ;;
        beta_learned) ACTIVE_ARMS="${ANCHOR_ARMS},${BETA_LEARNED_ARMS}${EXTRA_IMB}" ;;
        alpha)        ACTIVE_ARMS="${ANCHOR_ARMS},${ALPHA_ARMS},predicted_gamma_equal_learned_alpha,predicted_gamma_score_learned_alpha${EXTRA_IMB}" ;;
        scale_loss)   ACTIVE_ARMS="${ANCHOR_ARMS},${SCALE_LOSS_ARMS}${EXTRA_IMB}" ;;
        *)
            echo "ERROR: Unknown ABLA_GROUP='${ABLA_GROUP}' (expected all|tau|beta_fixed|beta_learned|alpha|scale_loss)" >&2
            exit 1
            ;;
    esac

    if [ -n "${ACTIVE_ARMS}" ]; then
        IFS=',' read -r -a TMP_A <<< "${ACTIVE_ARMS}"
        N_TASKS=$(( 15 * ${#TMP_A[@]} ))
    else
        N_TASKS=$(( 15 * N_ALL_ARMS ))
    fi
    MAX_SLOT=$(( (N_TASKS + 7) / 8 - 1 ))
    ARRAY_SPEC="0-${MAX_SLOT}"
    OUTPUT_ROOT="${SCRATCH_BASE}/icml_ablations_${CAMP}_full_b32_seed${SEED}"

    echo "=================================================================="
    echo "ICML Full Ablation Suite: ${CAMP} (group=${ABLA_GROUP}, seed=${SEED})"
    echo "  Design      : ${DESIGN}"
    echo "  Output root : ${OUTPUT_ROOT}"
    echo "  Tasks bound : <= ${N_TASKS} tasks -> array=${ARRAY_SPEC} (8 GCDs/node)"
    echo "=================================================================="

    if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY RUN] Would submit prepare -> array ${ARRAY_SPEC} -> analyze for ${CAMP} (${ABLA_GROUP})"
        continue
    fi

    EXPORT_BASE="ALL,PROJECT_DIR=${PROJECT_DIR},RUNNER=${RUNNER},DESIGN=${DESIGN},OUTPUT_ROOT=${OUTPUT_ROOT},CAPTURE_ROOT=${CAPTURE_ROOT},SEED=${SEED},PANELS=${PANELS},DEPTHS=${DEPTHS},ARMS=${ACTIVE_ARMS}"

    PREP_DEP=""
    if [ ! -f "${OUTPUT_ROOT}/experiment_manifest.json" ]; then
        PREP_ID=$(sbatch --parsable \
            --account="${ACCOUNT}" --partition="${PREPARE_PARTITION}" \
            --nodes=1 --ntasks=1 --cpus-per-task=7 --gpus-per-node=1 --mem=60G --time="${PREPARE_TIME}" \
            --job-name="abla_${CAMP}_prep" \
            --output="slurm_logs/icml_abla_${CAMP}_prep_%j.out" \
            --error="slurm_logs/icml_abla_${CAMP}_prep_%j.err" \
            --export="${EXPORT_BASE},STAGE=prepare" \
            "${SLURM_SCRIPT}")
        echo "  [Stage 1] Prepare job: ${PREP_ID}"
        PREP_DEP="--dependency=afterok:${PREP_ID}"
    fi

    RUN_CMD=(
        sbatch --parsable
        --account="${ACCOUNT}" --partition="${PARTITION}"
        --nodes=1 --ntasks=1 --cpus-per-task=56 --gpus-per-node=8 --mem=480G --time="${TRAIN_TIME}"
        --array="${ARRAY_SPEC}"
        --job-name="abla_${CAMP}_${ABLA_GROUP}"
        --output="slurm_logs/icml_abla_${CAMP}_${ABLA_GROUP}_%A_%a.out"
        --error="slurm_logs/icml_abla_${CAMP}_${ABLA_GROUP}_%A_%a.err"
        --export="${EXPORT_BASE},STAGE=run"
    )
    if [ -n "${PREP_DEP}" ]; then
        RUN_CMD+=("${PREP_DEP}")
    fi
    RUN_CMD+=("${SLURM_SCRIPT}")
    ARRAY_ID=$("${RUN_CMD[@]}")
    echo "  [Stage 2] Array job  : ${ARRAY_ID} (${ARRAY_SPEC})"

    EVAL_ID=$(sbatch --parsable \
        --dependency="afterany:${ARRAY_ID}" \
        --account="${ACCOUNT}" --partition="${PREPARE_PARTITION}" \
        --nodes=1 --ntasks=1 --cpus-per-task=7 --gpus-per-node=1 --mem=60G --time="${ANALYZE_TIME}" \
        --job-name="abla_${CAMP}_eval" \
        --output="slurm_logs/icml_abla_${CAMP}_eval_%j.out" \
        --error="slurm_logs/icml_abla_${CAMP}_eval_%j.err" \
        --export="${EXPORT_BASE},STAGE=analyze" \
        "${SLURM_SCRIPT}")
    echo "  [Stage 3] Analyze job: ${EVAL_ID}"
done
