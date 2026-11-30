#!/bin/bash
#SBATCH --job-name=hek_ru_icml
#SBATCH --account=project_465003516
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --gpus-per-node=8
#SBATCH --mem=480G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/hek293_icml_%A_%a.out
#SBATCH --error=slurm_logs/hek293_icml_%A_%a.err

# ==============================================================================
# LUMI-G 8-GCD Node-Packed Runner for the ICML HEK293 Real-Data Campaign
# (`R1a` 4-panel disjoint, `R1b` protocol-clash, `R2` blind QC/gamma audit,
#  `R3` sparse-to-deep binomial thinning, `R4` conserved human stalling sites).
#
# Packs up to 8 independent tasks concurrently per 4-MI250X (8-GCD) LUMI-G node.
# Usage: Prefer launching via `./submit_hek293_icml_real_lumi.sh`.
# ==============================================================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"
mkdir -p slurm_logs

SIF_IMAGE="${SIF_IMAGE:-/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif}"
VENV_DIR="${VENV_DIR:-.venv-lumi}"
DESIGN="${DESIGN:-config/experiment_designs/hek293_icml_real.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_hek293_icml}"
STAGE="${STAGE:-run}"
TASKS_PER_NODE="${TASKS_PER_NODE:-8}"
FORCE_FLAG="${FORCE_FLAG:-}"

if [[ "${VENV_DIR}" = /* ]]; then
    VENV_PATH="${VENV_DIR}"
else
    VENV_PATH="${PROJECT_DIR}/${VENV_DIR}"
fi

if [[ ! -f "${SIF_IMAGE}" ]]; then
    echo "ERROR: Singularity image not found at ${SIF_IMAGE}" >&2
    exit 1
fi
# NOTE: On LUMI, .venv-lumi/bin/python is a symlink to an in-container interpreter
# (e.g. /opt/conda/...), which is dangling on the host. Check bin/activate instead.
if [[ ! -f "${VENV_PATH}/bin/activate" ]]; then
    echo "ERROR: Virtualenv activate script not found at ${VENV_PATH}/bin/activate" >&2
    echo "  PROJECT_DIR=${PROJECT_DIR}" >&2
    echo "  VENV_DIR=${VENV_DIR} (override via VENV_DIR=/path/to/.venv-lumi)" >&2
    ls -la "${PROJECT_DIR}" >&2 || true
    exit 1
fi

BIND_ARGS=()
for mp in /pfs /scratch /projappl /flash; do
    if [[ -d "${mp}" ]]; then
        BIND_ARGS+=(-B "${mp}:${mp}")
    fi
done
BIND_ARGS+=(-B "${PROJECT_DIR}:${PROJECT_DIR}")
if [[ "${OUTPUT_ROOT}" = /* ]]; then
    mkdir -p "${OUTPUT_ROOT}"
    BIND_ARGS+=(-B "${OUTPUT_ROOT}:${OUTPUT_ROOT}")
fi
if [[ "${VENV_PATH}" != "${PROJECT_DIR}"/* ]]; then
    BIND_ARGS+=(-B "${VENV_PATH}:${VENV_PATH}")
fi

run_in_container() {
    singularity exec "${BIND_ARGS[@]}" "${SIF_IMAGE}" \
        bash -c 'source "$1/bin/activate" && export VIRTUAL_ENV="$1" && export PATH="$1/bin:$PATH" && cd "$2" && shift 2 && exec python3 "$@"' \
        _ "${VENV_PATH}" "${PROJECT_DIR}" "$@"
}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_DIR}"

echo "=================================================================="
echo "[LUMI HEK293 ICML] Job=${SLURM_JOB_ID:-local} ArrayTask=${SLURM_ARRAY_TASK_ID:-0}"
echo "  Node        : $(hostname)"
echo "  Stage       : ${STAGE}"
echo "  Container   : ${SIF_IMAGE}"
echo "  Virtualenv  : ${VENV_PATH}"
echo "  Design      : ${DESIGN}"
echo "  Output root : ${OUTPUT_ROOT}"
echo "=================================================================="

if [[ "${STAGE}" == "prepare" ]]; then
    run_in_container -u "${PROJECT_DIR}/run_hek293_icml_real.py" \
        --design "${DESIGN}" \
        --output-root "${OUTPUT_ROOT}" \
        --prepare
    exit 0
fi

if [[ "${STAGE}" == "analyze" ]]; then
    run_in_container -u "${PROJECT_DIR}/run_hek293_icml_real.py" \
        --design "${DESIGN}" \
        --output-root "${OUTPUT_ROOT}" \
        --analyze
    exit 0
fi

if [[ -n "${TASK_LIST_FILE:-}" && -f "${TASK_LIST_FILE}" ]]; then
    mapfile -t ALL_TASKS < "${TASK_LIST_FILE}"
else
    mapfile -t ALL_TASKS < <(
        run_in_container "${PROJECT_DIR}/run_hek293_icml_real.py" \
            --design "${DESIGN}" \
            --output-root "${OUTPUT_ROOT}" \
            --list-tasks
    )
fi

TOTAL_SELECTED="${#ALL_TASKS[@]}"
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-0}"
START_OFFSET=$(( ARRAY_ID * TASKS_PER_NODE ))

if (( START_OFFSET >= TOTAL_SELECTED )); then
    echo "[LUMI HEK293 ICML] Array index ${ARRAY_ID} (offset ${START_OFFSET}) >= ${TOTAL_SELECTED} tasks; nothing to do."
    exit 0
fi

MIOPEN_BASE="/tmp/miopen_hek_${USER:-user}_${SLURM_JOB_ID:-$$}_${ARRAY_ID}"
mkdir -p "${MIOPEN_BASE}"

declare -a PIDS=()
declare -a SLOT_TASKS=()

for (( slot = 0; slot < TASKS_PER_NODE; slot++ )); do
    pos=$(( START_OFFSET + slot ))
    if (( pos >= TOTAL_SELECTED )); then
        break
    fi
    task_idx="${ALL_TASKS[$pos]}"
    SLOT_TASKS+=("${task_idx}")

    slot_log="slurm_logs/hek293_icml_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_a${ARRAY_ID}_gcd${slot}_task${task_idx}.log"
    slot_miopen="${MIOPEN_BASE}/gcd_${slot}"
    mkdir -p "${slot_miopen}"

    echo "[LUMI HEK293 ICML] Launching global task ${task_idx} on GCD ${slot} -> ${slot_log}"
    (
        export ROCR_VISIBLE_DEVICES="${slot}"
        export HIP_VISIBLE_DEVICES=0
        export MIOPEN_USER_DB_PATH="${slot_miopen}"
        export MIOPEN_CUSTOM_CACHE_DIR="${slot_miopen}"
        export RIBOUNMIX_LOGGER_VERSION="slurm_${SLURM_JOB_ID:-local}_t${task_idx}"
        if [[ -n "${FORCE_FLAG}" ]]; then
            read -r -a EXTRA_ARGS <<< "${FORCE_FLAG}"
            run_in_container -u "${PROJECT_DIR}/run_hek293_icml_real.py" \
                --design "${DESIGN}" \
                --output-root "${OUTPUT_ROOT}" \
                --run-task "${task_idx}" \
                "${EXTRA_ARGS[@]}"
        else
            run_in_container -u "${PROJECT_DIR}/run_hek293_icml_real.py" \
                --design "${DESIGN}" \
                --output-root "${OUTPUT_ROOT}" \
                --run-task "${task_idx}"
        fi
    ) > "${slot_log}" 2>&1 &
    PIDS+=("$!")
done

FAILURES=0
for i in "${!PIDS[@]}"; do
    pid="${PIDS[$i]}"
    t_idx="${SLOT_TASKS[$i]}"
    if wait "${pid}"; then
        echo "[LUMI HEK293 ICML] Task ${t_idx} (PID ${pid}) finished OK."
    else
        rc=$?
        echo "[LUMI HEK293 ICML] ERROR: Task ${t_idx} (PID ${pid}) exited with code ${rc}!" >&2
        FAILURES=$(( FAILURES + 1 ))
    fi
done

rm -rf "${MIOPEN_BASE}" || true

if (( FAILURES > 0 )); then
    echo "[LUMI HEK293 ICML] ${FAILURES}/${#PIDS[@]} tasks on node failed." >&2
    exit 1
fi
echo "[LUMI HEK293 ICML] All ${#PIDS[@]} tasks on array slot ${ARRAY_ID} completed cleanly."
