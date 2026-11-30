#!/bin/bash
#SBATCH --job-name=ribounmix_competitors_t12
#SBATCH --account=project_465003516
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --gpus-per-node=8
#SBATCH --mem=480G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/competitors_t12_%A_%a.out
#SBATCH --error=slurm_logs/competitors_t12_%A_%a.err

# Tier 1 & Tier 2 External Competitor Baselines LUMI-G execution script
# (Choros, Choros->BiGRU, Codon-ComBat, Riboclette-Cond, Riboformer).
# Writes strictly to OUTPUT_ROOT (default: ${PROJECT_DIR}/results_competitors).
#
# Stages via STAGE={prepare|run|analyze}:
#   - prepare : ensures required capture datasets exist, then freezes portable
#               prepared folds, sequences, training-only QC scores, and task manifest.
#   - run     : packs 8 independent competitor tasks concurrently onto the 8 AMD MI250X GCDs
#               of 1 LUMI-G node.
#   - analyze : evaluates all completed competitor predictions on the 1,920 test genes
#               against K and q_bar (overall + queueing regimes) and joins RiboUnmix.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"

DESIGN="${DESIGN:-config/experiment_designs/competitors_tier1_tier2_tasep.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/results_competitors}"
BALANCED_CAPTURE_ROOT="${BALANCED_CAPTURE_ROOT:-Datasets/Synthetic_realistic_tasep_capture_data}"
IMBALANCED_CAPTURE_ROOT="${IMBALANCED_CAPTURE_ROOT:-Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data}"

STAGE="${STAGE:-run}"
PRESET="${PRESET:-all45}"
TIER="${TIER:-all}"
CAMPAIGNS="${CAMPAIGNS:-}"
PANELS="${PANELS:-}"
DEPTHS="${DEPTHS:-}"
METHODS="${METHODS:-}"
PENDING_ONLY="${PENDING_ONLY:-0}"
TASK_LIST_FILE="${TASK_LIST_FILE:-}"

SIF_IMAGE="${SIF_IMAGE:-/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif}"
VENV_DIR="${VENV_DIR:-.venv-lumi}"

if [ ! -f "${SIF_IMAGE}" ]; then
    echo "ERROR: Singularity image not found: ${SIF_IMAGE}" >&2
    exit 1
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MIOPEN_USER_DB_PATH="/tmp/${USER:-user}-miopen-comp-${SLURM_JOB_ID:-local}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "${MIOPEN_USER_DB_PATH}" "${OUTPUT_ROOT}" slurm_logs

echo "Container: ${SIF_IMAGE}; virtualenv: ${VENV_DIR}; root: ${OUTPUT_ROOT}; stage: ${STAGE}"

run_in_container() {
    singularity exec \
        -B /pfs:/pfs \
        -B /scratch:/scratch \
        -B /projappl:/projappl \
        -B /flash:/flash \
        -B "${PROJECT_DIR}:${PROJECT_DIR}" \
        -B "${OUTPUT_ROOT}:${OUTPUT_ROOT}" \
        "${SIF_IMAGE}" \
        bash -c "source '${PROJECT_DIR}/${VENV_DIR}/bin/activate' && cd '${PROJECT_DIR}' && $*"
}

needs_imbalanced_campaign() {
    if [ -n "${CAMPAIGNS}" ]; then
        case ",${CAMPAIGNS}," in
            *,imbalanced,*) return 0 ;;
            *) return 1 ;;
        esac
    fi
    if [ "${PRESET}" = "core9" ]; then
        return 1
    fi
    return 0
}

if [ "${STAGE}" = "prepare" ]; then
    if [ ! -f "${BALANCED_CAPTURE_ROOT}/manifest.json" ]; then
        rm -rf "${BALANCED_CAPTURE_ROOT}"
        echo "[Competitors Prepare] Generating balanced TASEP capture dataset at ${BALANCED_CAPTURE_ROOT}..."
        run_in_container "python3 -u run_synthetic_realistic_tasep_capture_bias.py prepare --output-root '${BALANCED_CAPTURE_ROOT}' --workers ${SLURM_CPUS_PER_TASK:-7}"
    fi
    if needs_imbalanced_campaign && [ ! -f "${IMBALANCED_CAPTURE_ROOT}/manifest.json" ]; then
        rm -rf "${IMBALANCED_CAPTURE_ROOT}"
        echo "[Competitors Prepare] Generating replica-imbalance TASEP capture dataset at ${IMBALANCED_CAPTURE_ROOT}..."
        run_in_container "python3 -u run_synthetic_realistic_tasep_capture_replica_imbalance.py prepare --output-root '${IMBALANCED_CAPTURE_ROOT}' --workers ${SLURM_CPUS_PER_TASK:-7}"
    fi
    PREP_ARGS="--preset '${PRESET}'"
    if [ -n "${CAMPAIGNS}" ]; then
        PREP_ARGS="${PREP_ARGS} --campaigns '${CAMPAIGNS}'"
    fi
    echo "[Competitors Prepare] Preparing portable competitor campaign metadata at ${OUTPUT_ROOT}..."
    run_in_container "python3 -u run_competitors_tier1_tier2.py --design '${DESIGN}' --output-root '${OUTPUT_ROOT}' --prepare ${PREP_ARGS}"
    exit 0
fi

if [ "${STAGE}" = "analyze" ]; then
    echo "[Competitors Analyze] Evaluating completed competitor tasks in ${OUTPUT_ROOT}..."
    run_in_container "python3 -u run_competitors_tier1_tier2.py --design '${DESIGN}' --output-root '${OUTPUT_ROOT}' --analyze"
    exit 0
fi

# STAGE=run: 8 tasks per LUMI-G node (1 task per AMD MI250X GCD)
FILTER_ARGS="--preset '${PRESET}' --tier '${TIER}'"
if [ -n "${CAMPAIGNS}" ]; then
    FILTER_ARGS="${FILTER_ARGS} --campaigns '${CAMPAIGNS}'"
fi
if [ -n "${PANELS}" ]; then
    FILTER_ARGS="${FILTER_ARGS} --panels '${PANELS}'"
fi
if [ -n "${DEPTHS}" ]; then
    FILTER_ARGS="${FILTER_ARGS} --depths '${DEPTHS}'"
fi
if [ -n "${METHODS}" ]; then
    FILTER_ARGS="${FILTER_ARGS} --methods '${METHODS}'"
fi
if [ "${PENDING_ONLY}" = "1" ]; then
    FILTER_ARGS="${FILTER_ARGS} --pending-only"
fi

if [ -n "${TASK_LIST_FILE}" ] && [ -f "${TASK_LIST_FILE}" ]; then
    echo "[Competitors Run] Loading frozen task list from ${TASK_LIST_FILE}"
    mapfile -t TASK_LIST < "${TASK_LIST_FILE}"
else
    mapfile -t TASK_LIST < <(
        run_in_container "python3 run_competitors_tier1_tier2.py --design '${DESIGN}' --output-root '${OUTPUT_ROOT}' --list-tasks ${FILTER_ARGS}"
    )
fi

TOTAL_TASKS="${#TASK_LIST[@]}"
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASKS_PER_NODE=8
START_OFFSET=$(( ARRAY_ID * TASKS_PER_NODE ))

if [ "${START_OFFSET}" -ge "${TOTAL_TASKS}" ]; then
    echo "[Competitors Run] Array index ${ARRAY_ID} (offset ${START_OFFSET}) >= filtered tasks (${TOTAL_TASKS}); nothing to run."
    exit 0
fi

PIDS=()
FAILED=0

for LOCAL_GPU in $(seq 0 $(( TASKS_PER_NODE - 1 ))); do
    LIST_INDEX=$(( START_OFFSET + LOCAL_GPU ))
    if [ "${LIST_INDEX}" -ge "${TOTAL_TASKS}" ]; then
        break
    fi
    TASK_ID="${TASK_LIST[${LIST_INDEX}]}"
    TASK_LOG="slurm_logs/competitors_t12_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_task_$(printf '%03d' "${TASK_ID}").log"
    (
        export ROCR_VISIBLE_DEVICES="${LOCAL_GPU}"
        export HIP_VISIBLE_DEVICES=0
        export MIOPEN_USER_DB_PATH="/tmp/${USER:-user}-miopen-comp-${SLURM_JOB_ID:-local}-gpu${LOCAL_GPU}"
        export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
        mkdir -p "${MIOPEN_USER_DB_PATH}"
        echo "[Competitors Run] task=${TASK_ID} host=$(hostname) ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES}"
        run_in_container "python3 -u run_competitors_tier1_tier2.py --design '${DESIGN}' --output-root '${OUTPUT_ROOT}' --run-task ${TASK_ID}"
    ) > "${TASK_LOG}" 2>&1 &
    PIDS+=("$!")
done

for PID in "${PIDS[@]}"; do
    if ! wait "${PID}"; then
        FAILED=1
    fi
done

if [ "${FAILED}" -ne 0 ]; then
    echo "ERROR: One or more competitor tasks in array slot ${ARRAY_ID} failed. Check slurm_logs/competitors_t12_*_task_*.log" >&2
    exit 1
fi

echo "[Competitors Run] Array slot ${ARRAY_ID} completed successfully."
