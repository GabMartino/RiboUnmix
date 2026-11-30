#!/bin/bash
set -euo pipefail

# Submit ICML Coherent Continuous-QC Main & Multi-Seed Campaigns on LUMI-G
#
# Examples:
#   1) Rerun ONLY the seed-42 continuous-QC / missing equal-pi tasks (45 neural + pooling tasks):
#        ONLY_SEED42_DELTA=1 ./submit_icml_coherent_main_lumi.sh
#   2) Full coherent main across all 3 designs on seed 42 (3 x 45 neural + 30 pooling tasks):
#        SEEDS=42 ./submit_icml_coherent_main_lumi.sh
#   3) Full 3-seed uncertainty campaign across all 3 designs (seeds 42, 43, 44):
#        SEEDS=42,43,44 ./submit_icml_coherent_main_lumi.sh
#   4) Dry run to preview SLURM submissions:
#        DRY_RUN=1 SEEDS=42,43,44 ./submit_icml_coherent_main_lumi.sh

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${PROJECT_DIR}"

SLURM_SCRIPT="${SLURM_SCRIPT:-run_icml_coherent_main_lumi.slurm}"
SCRATCH_BASE="${SCRATCH_BASE:-/pfs/lustrep1/scratch/project_465003516/${USER:-user}}"
PARTITION="${PARTITION:-standard-g}"
PREPARE_PARTITION="${PREPARE_PARTITION:-small-g}"
ACCOUNT="${ACCOUNT:-project_465003516}"
PREPARE_TIME="${PREPARE_TIME:-01:30:00}"
TRAIN_TIME="${TRAIN_TIME:-10:00:00}"
ANALYZE_TIME="${ANALYZE_TIME:-01:00:00}"

CAMPAIGNS="${CAMPAIGNS:-balanced,mixed_depth,replica_imbalance}"
SEEDS="${SEEDS:-42}"
ONLY_SEED42_DELTA="${ONLY_SEED42_DELTA:-0}"
PANELS="${PANELS:-}"
DEPTHS="${DEPTHS:-}"
ARMS_OVERRIDE="${ARMS:-}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p slurm_logs

IFS=',' read -r -a CAMP_ARR <<< "${CAMPAIGNS}"
IFS=',' read -r -a SEED_ARR <<< "${SEEDS}"

for CAMP in "${CAMP_ARR[@]}"; do
    case "${CAMP}" in
        balanced)
            RUNNER="run_ribounmix_tasep_quality.py"
            DESIGN="config/experiment_designs/icml_main_balanced_continuous_qc.yaml"
            CAPTURE_ROOT="Datasets/Synthetic_realistic_tasep_capture_data"
            DELTA_ARMS="predicted_gamma_score,pool_equal,pool_score"
            ;;
        mixed_depth)
            RUNNER="run_ribounmix_mixed_depth_quality.py"
            DESIGN="config/experiment_designs/icml_main_mixed_depth_continuous_qc.yaml"
            CAPTURE_ROOT="Datasets/Synthetic_realistic_tasep_capture_data"
            DELTA_ARMS="predicted_gamma_score,pool_equal,pool_score"
            ;;
        replica_imbalance)
            RUNNER="run_ribounmix_tasep_quality.py"
            DESIGN="config/experiment_designs/icml_main_replica_imbalance_continuous_qc.yaml"
            CAPTURE_ROOT="Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data"
            DELTA_ARMS="predicted_unity,predicted_gamma_equal,predicted_gamma_score,pool_equal,pool_score"
            ;;
        *)
            echo "ERROR: Unknown campaign '${CAMP}' (expected balanced, mixed_depth, or replica_imbalance)" >&2
            exit 1
            ;;
    esac

    for SEED in "${SEED_ARR[@]}"; do
        OUTPUT_ROOT="${SCRATCH_BASE}/icml_main_${CAMP}_continuous_qc_b32_seed${SEED}"
        ACTIVE_ARMS="${ARMS_OVERRIDE}"
        if [ -z "${ACTIVE_ARMS}" ] && [ "${ONLY_SEED42_DELTA}" = "1" ] && [ "${SEED}" = "42" ]; then
            ACTIVE_ARMS="${DELTA_ARMS}"
        fi

        # Upper-bound tasks: 15 cells x 5 arms = 75 -> 10 packed 8-GCD slots (0-9)
        if [ -n "${ACTIVE_ARMS}" ]; then
            IFS=',' read -r -a TMP_A <<< "${ACTIVE_ARMS}"
            N_TASKS=$(( 15 * ${#TMP_A[@]} ))
        else
            N_TASKS=75
        fi
        MAX_SLOT=$(( (N_TASKS + 7) / 8 - 1 ))
        ARRAY_SPEC="0-${MAX_SLOT}"

        echo "=================================================================="
        echo "ICML Coherent Main Campaign: ${CAMP} (seed=${SEED})"
        echo "  Design      : ${DESIGN}"
        echo "  Runner      : ${RUNNER}"
        echo "  Output root : ${OUTPUT_ROOT}"
        echo "  Arms filter : ${ACTIVE_ARMS:-ALL (5 arms x 15 cells = 75 tasks)}"
        echo "  Array spec  : ${ARRAY_SPEC} (8 GCDs/node)"
        echo "=================================================================="

        if [ "${DRY_RUN}" = "1" ]; then
            echo "[DRY RUN] Would submit prepare -> array ${ARRAY_SPEC} -> analyze for ${CAMP} seed=${SEED}"
            continue
        fi

        EXPORT_BASE="ALL,PROJECT_DIR=${PROJECT_DIR},RUNNER=${RUNNER},DESIGN=${DESIGN},OUTPUT_ROOT=${OUTPUT_ROOT},CAPTURE_ROOT=${CAPTURE_ROOT},SEED=${SEED},PANELS=${PANELS},DEPTHS=${DEPTHS},ARMS=${ACTIVE_ARMS}"

        PREP_DEP=""
        if [ ! -f "${OUTPUT_ROOT}/experiment_manifest.json" ]; then
            PREP_ID=$(sbatch --parsable \
                --account="${ACCOUNT}" --partition="${PREPARE_PARTITION}" \
                --nodes=1 --ntasks=1 --cpus-per-task=7 --gpus-per-node=1 --mem=60G --time="${PREPARE_TIME}" \
                --job-name="icml_${CAMP}_p${SEED}" \
                --output="slurm_logs/icml_${CAMP}_prep_s${SEED}_%j.out" \
                --error="slurm_logs/icml_${CAMP}_prep_s${SEED}_%j.err" \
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
            --job-name="icml_${CAMP}_r${SEED}"
            --output="slurm_logs/icml_${CAMP}_run_s${SEED}_%A_%a.out"
            --error="slurm_logs/icml_${CAMP}_run_s${SEED}_%A_%a.err"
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
            --job-name="icml_${CAMP}_e${SEED}" \
            --output="slurm_logs/icml_${CAMP}_eval_s${SEED}_%j.out" \
            --error="slurm_logs/icml_${CAMP}_eval_s${SEED}_%j.err" \
            --export="${EXPORT_BASE},STAGE=analyze" \
            "${SLURM_SCRIPT}")
        echo "  [Stage 3] Analyze job: ${EVAL_ID}"
    done
done
