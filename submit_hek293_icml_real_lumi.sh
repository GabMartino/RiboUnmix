#!/usr/bin/env bash
# ==============================================================================
# Smart LUMI-G Submission Wrapper for the ICML HEK293 Real-Data Campaign
# (`R1a`, `R1b`, `R2`, `R3`, `R4` across all 114 audited HEK293 datasets).
#
# Total campaign size: 7 panels x 4 arms = 28 tasks -> 4 packed 8-GCD LUMI-G nodes!
#
# Recommended 3-Step Workflow on LUMI:
#   Step 1 (Prepare audited 114 manifest, disjoint splits, train-only QC):
#     STAGE=prepare ./submit_hek293_icml_real_lumi.sh
#
#   Step 2 (Launch all 28 neural + competitor tasks across 4 8-GCD LUMI-G nodes):
#     STAGE=run ./submit_hek293_icml_real_lumi.sh
#     # Or submit prepare + dependent run + dependent analyze in one shot:
#     STAGE=all ./submit_hek293_icml_real_lumi.sh
#
#   Step 3 (Generate all R1a, R1b, R2, R3, R4 CSVs, LaTeX tables & PDF figures):
#     STAGE=analyze ./submit_hek293_icml_real_lumi.sh
#
# Optional Overrides & Filters:
#   VENV_DIR=/path/to/.venv-lumi STAGE=all ./submit_hek293_icml_real_lumi.sh
#   SUITES=r1a_four_panel,r1b_protocol_clash STAGE=run ./submit_hek293_icml_real_lumi.sh
#   ARMS=tier1_competitors STAGE=run ./submit_hek293_icml_real_lumi.sh
#   DRY_RUN=1 STAGE=all ./submit_hek293_icml_real_lumi.sh
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"
mkdir -p slurm_logs

ACCOUNT="${ACCOUNT:-project_465003516}"
PARTITION="${PARTITION:-standard-g}"
PREPARE_PARTITION="${PREPARE_PARTITION:-small-g}"
TIME_LIMIT="${TIME_LIMIT:-2-00:00:00}"
DESIGN="${DESIGN:-config/experiment_designs/hek293_icml_real.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_hek293_icml}"
STAGE="${STAGE:-run}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
WITH_ANALYZE="${WITH_ANALYZE:-1}"
SUITES="${SUITES:-}"
PANELS="${PANELS:-}"
ARMS="${ARMS:-}"
PENDING_ONLY="${PENDING_ONLY:-1}"
TASKS_PER_NODE="${TASKS_PER_NODE:-8}"
DRY_RUN="${DRY_RUN:-0}"

SIF_IMAGE="${SIF_IMAGE:-/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif}"
VENV_DIR="${VENV_DIR:-.venv-lumi}"

if [[ "${VENV_DIR}" = /* ]]; then
    VENV_PATH="${VENV_DIR}"
else
    VENV_PATH="${PROJECT_DIR}/${VENV_DIR}"
fi

COMMON_EXPORT="ALL,PROJECT_DIR=${PROJECT_DIR},DESIGN=${DESIGN},OUTPUT_ROOT=${OUTPUT_ROOT},SIF_IMAGE=${SIF_IMAGE},VENV_DIR=${VENV_DIR}"

run_py() {
    # NOTE: On LUMI, .venv-lumi/bin/python is a symlink into the Singularity container,
    # so check bin/activate (regular file) rather than host-side -x bin/python!
    if [[ -f "${SIF_IMAGE}" && -f "${VENV_PATH}/bin/activate" ]] && command -v singularity >/dev/null 2>&1; then
        local bind_args=()
        for mp in /pfs /scratch /projappl /flash; do
            [[ -d "${mp}" ]] && bind_args+=(-B "${mp}:${mp}")
        done
        bind_args+=(-B "${PROJECT_DIR}:${PROJECT_DIR}")
        if [[ "${OUTPUT_ROOT}" = /* ]]; then
            mkdir -p "${OUTPUT_ROOT}"
            bind_args+=(-B "${OUTPUT_ROOT}:${OUTPUT_ROOT}")
        fi
        if [[ "${VENV_PATH}" != "${PROJECT_DIR}"/* ]]; then
            bind_args+=(-B "${VENV_PATH}:${VENV_PATH}")
        fi
        singularity exec "${bind_args[@]}" "${SIF_IMAGE}" \
            bash -c 'source "$1/bin/activate" && export VIRTUAL_ENV="$1" && export PATH="$1/bin:$PATH" && cd "$2" && shift 2 && exec python3 "$@"' \
            _ "${VENV_PATH}" "${PROJECT_DIR}" "$@"
    elif [[ -x "${VENV_PATH}/bin/python" ]]; then
        "${VENV_PATH}/bin/python" "$@"
    elif [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
        "${PROJECT_DIR}/.venv/bin/python" "$@"
    else
        python3 "$@"
    fi
}

if [[ "${STAGE}" == "status" ]]; then
    run_py "${PROJECT_DIR}/run_hek293_icml_real.py" \
        --design "${DESIGN}" \
        --output-root "${OUTPUT_ROOT}" \
        --status
    exit 0
fi

if [[ "${STAGE}" == "prepare" ]]; then
    CMD=(
        sbatch
        --account="${ACCOUNT}"
        --partition="${PREPARE_PARTITION}"
        --nodes=1
        --gpus-per-node=1
        --cpus-per-task=7
        --mem=60G
        --time=01:00:00
        --export="${COMMON_EXPORT},STAGE=prepare"
        run_hek293_icml_real_lumi.slurm
    )
    echo "[Submit HEK293] ${CMD[*]}"
    [[ "${DRY_RUN}" == "1" ]] || "${CMD[@]}"
    exit 0
fi

if [[ "${STAGE}" == "analyze" ]]; then
    CMD=(
        sbatch
        --account="${ACCOUNT}"
        --partition="${PREPARE_PARTITION}"
        --nodes=1
        --gpus-per-node=1
        --cpus-per-task=7
        --mem=60G
        --time=01:00:00
        --export="${COMMON_EXPORT},STAGE=analyze"
        run_hek293_icml_real_lumi.slurm
    )
    echo "[Submit HEK293] ${CMD[*]}"
    [[ "${DRY_RUN}" == "1" ]] || "${CMD[@]}"
    exit 0
fi

if [[ "${STAGE}" == "all" ]]; then
    echo "[Submit HEK293] Chained submission: Stage 1 (prepare) -> Stage 2 (4-node 8-GCD array) -> Stage 3 (analyze)"
    PREP_CMD=(
        sbatch --parsable
        --account="${ACCOUNT}"
        --partition="${PREPARE_PARTITION}"
        --nodes=1 --gpus-per-node=1 --cpus-per-task=7 --mem=60G --time=01:00:00
        --export="${COMMON_EXPORT},STAGE=prepare"
        run_hek293_icml_real_lumi.slurm
    )
    RUN_DEP_ARGS=()
    if [[ "${FORCE_PREPARE}" != "1" && -f "${OUTPUT_ROOT}/experiment_manifest.json" ]]; then
        echo "  [Stage 1] Skipping prepare (${OUTPUT_ROOT}/experiment_manifest.json already exists; set FORCE_PREPARE=1 to re-run)."
    elif [[ "${DRY_RUN}" == "1" ]]; then
        echo "  1) ${PREP_CMD[*]}"
        RUN_DEP_ARGS=(--dependency="afterok:<PREP_JOB>")
    else
        PREP_JID="$("${PREP_CMD[@]}")"
        echo "  Submitted prepare job: ${PREP_JID}"
        RUN_DEP_ARGS=(--dependency="afterok:${PREP_JID}")
    fi

    RUN_CMD=(
        sbatch --parsable
        --account="${ACCOUNT}"
        --partition="${PARTITION}"
        --time="${TIME_LIMIT}"
        --array="0-3"
        --export="${COMMON_EXPORT},STAGE=run,TASKS_PER_NODE=${TASKS_PER_NODE}"
    )
    if (( ${#RUN_DEP_ARGS[@]} > 0 )); then
        RUN_CMD+=("${RUN_DEP_ARGS[@]}")
    fi
    RUN_CMD+=(run_hek293_icml_real_lumi.slurm)
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "  2) ${RUN_CMD[*]}"
        echo "  3) sbatch --parsable --dependency=afterok:<RUN_JOB> --account=${ACCOUNT} --partition=${PREPARE_PARTITION} --nodes=1 --gpus-per-node=1 --cpus-per-task=7 --mem=60G --time=01:00:00 --export=${COMMON_EXPORT},STAGE=analyze run_hek293_icml_real_lumi.slurm"
        exit 0
    fi
    RUN_JID="$("${RUN_CMD[@]}")"
    echo "  Submitted 28-task run array (0-3): ${RUN_JID}"
    ANA_CMD=(
        sbatch --parsable
        --dependency="afterok:${RUN_JID}"
        --account="${ACCOUNT}"
        --partition="${PREPARE_PARTITION}"
        --nodes=1 --gpus-per-node=1 --cpus-per-task=7 --mem=60G --time=01:00:00
        --export="${COMMON_EXPORT},STAGE=analyze"
        run_hek293_icml_real_lumi.slurm
    )
    ANA_JID="$("${ANA_CMD[@]}")"
    echo "  Submitted dependent analyze job: ${ANA_JID}"
    exit 0
fi

# STAGE=run: query matching pending tasks and pack 8 per LUMI-G node
LIST_ARGS=(
    "${PROJECT_DIR}/run_hek293_icml_real.py"
    --design "${DESIGN}"
    --output-root "${OUTPUT_ROOT}"
    --list-tasks
    --suites "${SUITES}"
    --panels "${PANELS}"
    --arms "${ARMS}"
)
if [[ "${PENDING_ONLY}" == "1" ]]; then
    LIST_ARGS+=(--pending-only)
fi

mapfile -t MATCHED_TASKS < <(run_py "${LIST_ARGS[@]}")
NUM_TASKS="${#MATCHED_TASKS[@]}"

if (( NUM_TASKS == 0 )); then
    echo "[Submit HEK293] 0 pending tasks matched filters (SUITES=${SUITES:-all}, PANELS=${PANELS:-all}, ARMS=${ARMS:-all})."
    exit 0
fi

NUM_NODES=$(( (NUM_TASKS + TASKS_PER_NODE - 1) / TASKS_PER_NODE ))
MAX_ARRAY=$(( NUM_NODES - 1 ))

mkdir -p "${OUTPUT_ROOT}/task_lists"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
TASK_LIST_FILE="${PROJECT_DIR}/${OUTPUT_ROOT}/task_lists/tasks_${STAMP}.txt"
if [[ "${OUTPUT_ROOT}" = /* ]]; then
    TASK_LIST_FILE="${OUTPUT_ROOT}/task_lists/tasks_${STAMP}.txt"
fi
printf "%s\n" "${MATCHED_TASKS[@]}" > "${TASK_LIST_FILE}"

echo "[Submit HEK293] Matched ${NUM_TASKS} tasks -> ${NUM_NODES} LUMI-G node(s) (--array=0-${MAX_ARRAY}, ${TASKS_PER_NODE} GCDs/node)"
echo "[Submit HEK293] Frozen task list: ${TASK_LIST_FILE}"

CMD=(
    sbatch --parsable
    --account="${ACCOUNT}"
    --partition="${PARTITION}"
    --time="${TIME_LIMIT}"
    --array="0-${MAX_ARRAY}"
    --export="${COMMON_EXPORT},STAGE=run,TASKS_PER_NODE=${TASKS_PER_NODE},TASK_LIST_FILE=${TASK_LIST_FILE}"
    run_hek293_icml_real_lumi.slurm
)
echo "[Submit HEK293] ${CMD[*]}"
if [[ "${DRY_RUN}" == "1" ]]; then
    if [[ "${WITH_ANALYZE}" == "1" ]]; then
        echo "[Submit HEK293] Would chain dependent analyze job (--dependency=afterany:<RUN_JOB>)"
    fi
    exit 0
fi
RUN_JID="$("${CMD[@]}")"
echo "[Submit HEK293] Submitted pending run array (0-${MAX_ARRAY}): ${RUN_JID}"
if [[ "${WITH_ANALYZE}" == "1" ]]; then
    ANA_CMD=(
        sbatch --parsable
        --dependency="afterany:${RUN_JID}"
        --account="${ACCOUNT}"
        --partition="${PREPARE_PARTITION}"
        --nodes=1 --gpus-per-node=1 --cpus-per-task=7 --mem=60G --time=01:00:00
        --export="${COMMON_EXPORT},STAGE=analyze"
        run_hek293_icml_real_lumi.slurm
    )
    ANA_JID="$("${ANA_CMD[@]}")"
    echo "[Submit HEK293] Submitted dependent analyze job (afterany): ${ANA_JID}"
fi
