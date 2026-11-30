#!/bin/bash
#SBATCH --job-name=icml_ru_main
#SBATCH --account=project_465003516
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --gpus-per-node=8
#SBATCH --mem=480G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/icml_ru_main_%A_%a.out
#SBATCH --error=slurm_logs/icml_ru_main_%A_%a.err

# Unified LUMI-G worker script for ICML Coherent Main & Multi-Seed Campaigns
# (balanced, mixed_depth, replica_imbalance — all with continuous quality_score_01 & identical pure-NB2 loss).
#
# Invoked by submit_icml_coherent_main_lumi.sh via STAGE={prepare|run|analyze}.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"

RUNNER="${RUNNER:?RUNNER must be set (run_ribounmix_tasep_quality.py or run_ribounmix_mixed_depth_quality.py)}"
DESIGN="${DESIGN:?DESIGN must be set}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT must be set}"
CAPTURE_ROOT="${CAPTURE_ROOT:?CAPTURE_ROOT must be set}"
SEED="${SEED:-42}"
STAGE="${STAGE:-run}"
PANELS="${PANELS:-}"
DEPTHS="${DEPTHS:-}"
ARMS="${ARMS:-}"
KIND="${KIND:-all}"

SIF_IMAGE="${SIF_IMAGE:-/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif}"
VENV_DIR="${VENV_DIR:-.venv-lumi}"

if [ ! -f "${SIF_IMAGE}" ]; then
    echo "ERROR: Singularity image not found: ${SIF_IMAGE}" >&2
    exit 1
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MIOPEN_USER_DB_PATH="/tmp/${USER:-user}-miopen-cache-${SLURM_JOB_ID:-local}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "${MIOPEN_USER_DB_PATH}" slurm_logs

run_in_container() {
    singularity exec \
        -B /pfs:/pfs \
        -B /scratch:/scratch \
        -B /projappl:/projappl \
        -B /flash:/flash \
        -B "${PROJECT_DIR}:${PROJECT_DIR}" \
        "${SIF_IMAGE}" \
        bash -c "source '${PROJECT_DIR}/${VENV_DIR}/bin/activate' && cd '${PROJECT_DIR}' && $*"
}

if [ "${STAGE}" = "prepare" ]; then
    if [ ! -f "${CAPTURE_ROOT}/manifest.json" ]; then
        echo "ERROR: Capture dataset manifest missing at ${CAPTURE_ROOT}/manifest.json" >&2
        exit 1
    fi
    if [ -f "${OUTPUT_ROOT}/experiment_manifest.json" ]; then
        echo "[ICML Main Prepare] ${OUTPUT_ROOT}/experiment_manifest.json already exists; skipping prepare."
        exit 0
    fi
    if [ -d "${OUTPUT_ROOT}" ]; then
        rm -rf "${OUTPUT_ROOT}"
    fi
    echo "[ICML Main Prepare] Preparing ${OUTPUT_ROOT} (design=${DESIGN}, seed=${SEED})"
    run_in_container "python3 -u '${RUNNER}' --design '${DESIGN}' --output-root '${OUTPUT_ROOT}' --seed ${SEED} --prepare"
    exit 0
fi

if [ "${STAGE}" = "analyze" ]; then
    echo "[ICML Main Analyze] Evaluating ${OUTPUT_ROOT}"
    run_in_container "python3 -u analyses/analyze_ribounmix_tasep_quality.py --run-root '${OUTPUT_ROOT}'"
    exit 0
fi

# STAGE=run: pack 8 pending tasks onto the 8 AMD MI250X GCDs of 1 LUMI-G node
FILTER_ARGS="--pending-only"
if [ -n "${PANELS}" ]; then
    FILTER_ARGS="${FILTER_ARGS} --panels '${PANELS}'"
fi
if [ -n "${DEPTHS}" ]; then
    FILTER_ARGS="${FILTER_ARGS} --depths '${DEPTHS}'"
fi
if [ -n "${ARMS}" ]; then
    FILTER_ARGS="${FILTER_ARGS} --arms '${ARMS}'"
fi
if [ -n "${KIND}" ] && [ "${KIND}" != "all" ]; then
    FILTER_ARGS="${FILTER_ARGS} --kind '${KIND}'"
fi

mapfile -t TASK_LIST < <(
    run_in_container "python3 '${RUNNER}' --output-root '${OUTPUT_ROOT}' --list-tasks ${FILTER_ARGS}"
)

TOTAL_TASKS="${#TASK_LIST[@]}"
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASKS_PER_NODE=8
START_OFFSET=$(( ARRAY_ID * TASKS_PER_NODE ))

if [ "${START_OFFSET}" -ge "${TOTAL_TASKS}" ]; then
    echo "[ICML Main Run] Array slot ${ARRAY_ID} (offset ${START_OFFSET}) >= pending tasks (${TOTAL_TASKS}); nothing to run."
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
    TASK_LOG="slurm_logs/icml_ru_main_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_slot${ARRAY_ID}_task_$(printf '%03d' "${TASK_ID}").log"
    (
        export ROCR_VISIBLE_DEVICES="${LOCAL_GPU}"
        export HIP_VISIBLE_DEVICES=0
        export MIOPEN_USER_DB_PATH="/tmp/${USER:-user}-miopen-${SLURM_JOB_ID:-local}-gpu${LOCAL_GPU}"
        export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
        mkdir -p "${MIOPEN_USER_DB_PATH}"
        echo "[ICML Main Run] root=${OUTPUT_ROOT} task=${TASK_ID} host=$(hostname) gcd=${LOCAL_GPU}"
        run_in_container "python3 -u '${RUNNER}' --output-root '${OUTPUT_ROOT}' --run-task ${TASK_ID}"
    ) > "${TASK_LOG}" 2>&1 &
    PIDS+=("$!")
done

for PID in "${PIDS[@]}"; do
    if ! wait "${PID}"; then
        FAILED=1
    fi
done

if [ "${FAILED}" -ne 0 ]; then
    echo "ERROR: One or more tasks in array slot ${ARRAY_ID} failed. Check slurm_logs/icml_ru_main_*_task_*.log" >&2
    exit 1
fi
echo "[ICML Main Run] Array slot ${ARRAY_ID} completed cleanly."
