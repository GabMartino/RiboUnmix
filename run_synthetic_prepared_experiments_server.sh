#!/usr/bin/env bash
# Run the controlled synthetic studies on an ordinary multi-GPU server.
#
# This wrapper owns only orchestration. Scientific task construction, immutable
# manifests, code/data hash checks, task locks, exact-state continuation, and
# exports remain in the corresponding Python launchers.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-${SCRIPT_DIR}}"
PROJECT_DIR="$(cd "${PROJECT_DIR}" && pwd)"

if [[ -z "${VENV_PATH:-}" ]]; then
    if [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
        VENV_PATH="${PROJECT_DIR}/.venv"
    else
        VENV_PATH="${PROJECT_DIR}/../venvs/queuing_ribo_venv"
    fi
fi
if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
    echo "Python environment is not usable: ${VENV_PATH}" >&2
    exit 2
fi
VENV_PATH="$(cd "${VENV_PATH}" && pwd)"
PYTHON_BIN="${VENV_PATH}/bin/python"

SYNTHETIC_RUN_BASE="${SYNTHETIC_RUN_BASE:-${PROJECT_DIR}/results/synthetic_controlled_server_seed42}"
SOURCE_ROOT="${SOURCE_ROOT:-${SYNTHETIC_RUN_BASE}/controlled_bias}"
LOSS_ROOT="${LOSS_ROOT:-${SYNTHETIC_RUN_BASE}/loss_ablation}"
BASELINE_ROOT="${BASELINE_ROOT:-${SYNTHETIC_RUN_BASE}/joint_baselines}"
RNG_AUDIT_ROOT="${RNG_AUDIT_ROOT:-${SYNTHETIC_RUN_BASE}/analyses/rng_audit}"
ANALYSIS_TAG="${ANALYSIS_TAG:-final}"
ANALYSIS_ROOT="${ANALYSIS_ROOT:-${SYNTHETIC_RUN_BASE}/analyses/${ANALYSIS_TAG}}"
TASK_LOG_ROOT="${TASK_LOG_ROOT:-${SYNTHETIC_RUN_BASE}/server_task_logs}"

GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
CONTINUE_ON_FAILURE="${CONTINUE_ON_FAILURE:-0}"
SOURCE_TASKS="${SOURCE_TASKS:-all}"
LOSS_TASKS="${LOSS_TASKS:-all}"
BASELINE_TASKS="${BASELINE_TASKS:-all}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

ACTION="${1:-status}"
cd "${PROJECT_DIR}"

usage() {
    cat <<'EOF'
Usage: run_synthetic_prepared_experiments_server.sh ACTION

Actions:
  prepare             prepare the controlled, loss, and baseline manifests
  audit-rng           audit the prepared count RNG streams (CPU only)
  train-controlled    fresh-run selected controlled-bias tasks
  train-loss          fresh-run selected loss-ablation tasks
  train-baselines     fresh-run selected joint/independent baseline tasks
  train-all           fresh-run all three GPU campaigns
  resume-controlled   exactly resume/skip selected controlled-bias tasks
  resume-loss         exactly resume/skip selected loss-ablation tasks
  resume-baselines    exactly resume/skip selected baseline tasks
  resume-all          exactly resume/skip all three GPU campaigns
  analyze             run all final CPU-only analyses; requires complete fits
  full                prepare, audit, exactly resume/run all fits, then analyze
  status              print manifest and per-task execution status
  help                show this message

Important environment variables:
  VENV_PATH            virtual environment containing the project dependencies
  SYNTHETIC_RUN_BASE   parent directory for this coherent campaign
  GPU_IDS              comma-separated physical GPU IDs, e.g. 0,1,2,3
  SOURCE_TASKS         all, a comma list, or ranges such as 0-2,6,9-11
  LOSS_TASKS           same syntax; valid indices are 0-7
  BASELINE_TASKS       same syntax; valid indices are 0-11
  CONTINUE_ON_FAILURE  0 (default) or 1 within each GPU queue
  ANALYSIS_TAG         output subdirectory name for final analyses

The `full` action is restart-safe only when interrupted tasks retain exactly
one complete last.ckpt. It refuses a weights-only restart disguised as an
exact continuation. Controlled, loss, and baseline actions use independent
launcher locks and may run concurrently. Each Python driver additionally owns
a per-task nonblocking lock, so a duplicate task is refused rather than run.
EOF
}

require_file() {
    local path="$1"
    if [[ ! -f "${path}" ]]; then
        echo "Required file is missing: ${path}" >&2
        exit 2
    fi
}

validate_boolean() {
    local name="$1"
    local value="$2"
    if [[ "${value}" != "0" && "${value}" != "1" ]]; then
        echo "${name} must be 0 or 1; got ${value}" >&2
        exit 2
    fi
}

declare -a GPU_ARRAY=()
parse_gpu_ids() {
    local raw_gpu
    local -A seen=()
    IFS=',' read -r -a raw_gpus <<< "${GPU_IDS}"
    for raw_gpu in "${raw_gpus[@]}"; do
        raw_gpu="${raw_gpu//[[:space:]]/}"
        if [[ ! "${raw_gpu}" =~ ^[0-9]+$ ]]; then
            echo "GPU_IDS must be distinct non-negative integer IDs; got '${GPU_IDS}'" >&2
            exit 2
        fi
        if [[ -n "${seen[${raw_gpu}]:-}" ]]; then
            echo "GPU_IDS contains duplicate GPU ${raw_gpu}" >&2
            exit 2
        fi
        seen["${raw_gpu}"]=1
        GPU_ARRAY+=("${raw_gpu}")
    done
    if (( ${#GPU_ARRAY[@]} == 0 )); then
        echo "GPU_IDS did not contain a GPU" >&2
        exit 2
    fi
}

validate_environment() {
    require_file "${PROJECT_DIR}/run_synthetic_controlled_bias.py"
    require_file "${PROJECT_DIR}/run_synthetic_loss_ablation.py"
    require_file "${PROJECT_DIR}/run_synthetic_joint_baselines.py"
    require_file "${PROJECT_DIR}/main_ribounmix_multidataset.py"
    "${PYTHON_BIN}" - <<'PY'
import hydra
import lightning
import numpy
import pandas
import pyarrow
import torch
import yaml

print(
    "Environment: "
    f"torch={torch.__version__}, lightning={lightning.__version__}, "
    f"hydra={hydra.__version__}, CUDA runtime={torch.version.cuda}"
)
PY
}

print_run_contract() {
    echo "Action:             ${ACTION}"
    echo "Project:            ${PROJECT_DIR}"
    echo "Python:             ${PYTHON_BIN}"
    echo "Campaign base:      ${SYNTHETIC_RUN_BASE}"
    echo "Controlled root:    ${SOURCE_ROOT}"
    echo "Loss root:          ${LOSS_ROOT}"
    echo "Baseline root:      ${BASELINE_ROOT}"
    echo "Analysis root:      ${ANALYSIS_ROOT}"
    echo "Physical GPU IDs:   ${GPU_IDS}"
    echo "Controlled tasks:   ${SOURCE_TASKS}"
    echo "Loss tasks:         ${LOSS_TASKS}"
    echo "Baseline tasks:     ${BASELINE_TASKS}"
    echo "Continue on failure:${CONTINUE_ON_FAILURE}"
}

validate_gpus() {
    local gpu
    for gpu in "${GPU_ARRAY[@]}"; do
        CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" - "${gpu}" <<'PY'
import sys
import torch

physical_id = sys.argv[1]
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit(
        f"GPU {physical_id}: CUDA_VISIBLE_DEVICES did not expose exactly one CUDA GPU"
    )
if not torch.cuda.is_bf16_supported():
    raise SystemExit(f"GPU {physical_id}: BF16 is required by the frozen configuration")
print(f"GPU {physical_id}: {torch.cuda.get_device_name(0)} (BF16 supported)")
PY
    done
}

prepare_one() {
    local label="$1"
    local root="$2"
    shift 2
    if [[ -f "${root}/experiment_manifest.json" ]]; then
        echo "[prepare] ${label}: reusing ${root}/experiment_manifest.json"
        "$@"
        return
    fi
    if [[ -e "${root}" ]]; then
        echo "[prepare] ${label}: ${root} exists without experiment_manifest.json" >&2
        echo "Choose a new root or inspect the incomplete preparation manually." >&2
        exit 2
    fi
    echo "[prepare] ${label}: ${root}"
    "$@"
}

validate_source_code_snapshot() {
    "${PYTHON_BIN}" - "${PROJECT_DIR}" "${SOURCE_ROOT}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

project = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
manifest = root / "experiment_manifest.json"
plan = json.loads(manifest.read_text(encoding="utf-8"))
mismatches = []
for relative, expected in plan.get("code_sha256", {}).items():
    path = project / relative
    if not path.is_file():
        mismatches.append(f"missing {relative}")
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        mismatches.append(f"{relative}: manifest={expected}, current={digest}")
if mismatches:
    raise SystemExit(
        "Prepared controlled campaign does not match this checkout:\n  "
        + "\n  ".join(mismatches)
        + "\nUse a new SYNTHETIC_RUN_BASE or restore the exact prepared code snapshot."
    )
print(f"Controlled source code snapshot verified: {len(plan.get('code_sha256', {}))} files")
PY
}

prepare_campaigns() {
    mkdir -p "${SYNTHETIC_RUN_BASE}"
    prepare_one controlled "${SOURCE_ROOT}" \
        "${PYTHON_BIN}" -u run_synthetic_controlled_bias.py \
        --output-root "${SOURCE_ROOT}" --prepare
    validate_source_code_snapshot
    prepare_one loss "${LOSS_ROOT}" \
        "${PYTHON_BIN}" -u run_synthetic_loss_ablation.py \
        --source-root "${SOURCE_ROOT}" --output-root "${LOSS_ROOT}" --prepare
    prepare_one baselines "${BASELINE_ROOT}" \
        "${PYTHON_BIN}" -u run_synthetic_joint_baselines.py \
        --source-root "${SOURCE_ROOT}" --output-root "${BASELINE_ROOT}" --prepare
}

declare -a SELECTED_TASKS=()
parse_task_spec() {
    local spec="$1"
    local task_count="$2"
    local label="$3"
    local token start end index
    local -A seen=()
    SELECTED_TASKS=()
    if [[ "${spec}" == "all" ]]; then
        for ((index = 0; index < task_count; index++)); do
            SELECTED_TASKS+=("${index}")
        done
        return
    fi
    IFS=',' read -r -a tokens <<< "${spec}"
    for token in "${tokens[@]}"; do
        token="${token//[[:space:]]/}"
        if [[ "${token}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
            start="${BASH_REMATCH[1]}"
            end="${BASH_REMATCH[2]}"
            if (( start > end )); then
                echo "${label} task range is descending: ${token}" >&2
                exit 2
            fi
        elif [[ "${token}" =~ ^[0-9]+$ ]]; then
            start="${token}"
            end="${token}"
        else
            echo "Invalid ${label} task specification: ${spec}" >&2
            exit 2
        fi
        for ((index = start; index <= end; index++)); do
            if (( index < 0 || index >= task_count )); then
                echo "${label} task ${index} is outside 0..$((task_count - 1))" >&2
                exit 2
            fi
            if [[ -z "${seen[${index}]:-}" ]]; then
                seen["${index}"]=1
                SELECTED_TASKS+=("${index}")
            fi
        done
    done
    if (( ${#SELECTED_TASKS[@]} == 0 )); then
        echo "No ${label} tasks selected" >&2
        exit 2
    fi
}

validate_manifest_task_count() {
    local manifest="$1"
    local expected="$2"
    local label="$3"
    "${PYTHON_BIN}" - "${manifest}" "${expected}" "${label}" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
expected = int(sys.argv[2])
label = sys.argv[3]
if not path.is_file():
    raise SystemExit(f"{label}: missing manifest {path}; run prepare first")
plan = json.loads(path.read_text(encoding="utf-8"))
tasks = plan.get("tasks", [])
indices = [task.get("index") for task in tasks]
if len(tasks) != expected or indices != list(range(expected)):
    raise SystemExit(
        f"{label}: expected {expected} ordered tasks, found {len(tasks)} with indices {indices}"
    )
campaign_root = path.parent
for task in tasks:
    expected_root = campaign_root / "runs" / task["task_id"]
    if Path(task["root"]).resolve() != expected_root:
        raise SystemExit(
            f"{label}: manifest task root is not under the selected campaign root: "
            f"{task['root']} != {expected_root}. Do not copy prepared campaigns to a new path."
        )
print(f"{label}: validated {len(tasks)} tasks from {path}")
PY
}

run_gpu_queue() {
    local label="$1"
    local gpu="$2"
    local driver="$3"
    local root="$4"
    local mode_flag="$5"
    shift 5
    local -a prefix=("$@")
    local task outer_log task_status=0
    for task in ${QUEUE_TASKS}; do
        outer_log="${TASK_LOG_ROOT}/${label}/task_$(printf '%02d' "${task}")_${mode_flag#--}.log"
        echo "[${label}][GPU ${gpu}] task ${task} -> ${outer_log}"
        if CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -u "${driver}" \
            "${prefix[@]}" "${mode_flag}" "${task}" >"${outer_log}" 2>&1; then
            echo "[${label}][GPU ${gpu}] task ${task} complete"
        else
            task_status=1
            echo "[${label}][GPU ${gpu}] task ${task} failed; inspect ${outer_log}" >&2
            if [[ "${CONTINUE_ON_FAILURE}" == "0" ]]; then
                return 1
            fi
        fi
    done
    return "${task_status}"
}

declare -a POOL_PIDS=()
pool_cleanup() {
    local pid
    for pid in "${POOL_PIDS[@]:-}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}

run_task_pool() {
    local label="$1"
    local driver="$2"
    local root="$3"
    local expected_count="$4"
    local task_spec="$5"
    local mode="$6"
    shift 6
    local -a prefix=("$@")
    local mode_flag queue_index position task pid pool_status=0
    local -a queues=()

    validate_manifest_task_count "${root}/experiment_manifest.json" "${expected_count}" "${label}"
    parse_task_spec "${task_spec}" "${expected_count}" "${label}"
    mode_flag="--run-task"
    if [[ "${mode}" == "resume" ]]; then
        mode_flag="--resume-task"
    elif [[ "${mode}" != "fresh" ]]; then
        echo "Internal error: mode must be fresh or resume" >&2
        exit 2
    fi

    mkdir -p "${TASK_LOG_ROOT}/${label}"
    for ((queue_index = 0; queue_index < ${#GPU_ARRAY[@]}; queue_index++)); do
        queues[queue_index]=""
    done
    for position in "${!SELECTED_TASKS[@]}"; do
        task="${SELECTED_TASKS[position]}"
        queue_index=$((position % ${#GPU_ARRAY[@]}))
        queues[queue_index]+=" ${task}"
    done

    echo "[${label}] mode=${mode}; tasks=${SELECTED_TASKS[*]}; GPUs=${GPU_ARRAY[*]}"
    POOL_PIDS=()
    trap pool_cleanup INT TERM
    for queue_index in "${!GPU_ARRAY[@]}"; do
        if [[ -z "${queues[queue_index]// /}" ]]; then
            continue
        fi
        QUEUE_TASKS="${queues[queue_index]}" run_gpu_queue \
            "${label}" "${GPU_ARRAY[queue_index]}" "${driver}" "${root}" \
            "${mode_flag}" "${prefix[@]}" &
        POOL_PIDS+=("$!")
    done
    for pid in "${POOL_PIDS[@]}"; do
        if ! wait "${pid}"; then
            pool_status=1
        fi
    done
    POOL_PIDS=()
    trap - INT TERM
    if (( pool_status != 0 )); then
        echo "[${label}] at least one GPU queue failed" >&2
        return 1
    fi
}

run_controlled() {
    local mode="$1"
    run_task_pool controlled run_synthetic_controlled_bias.py "${SOURCE_ROOT}" 12 \
        "${SOURCE_TASKS}" "${mode}" --output-root "${SOURCE_ROOT}"
}

run_loss() {
    local mode="$1"
    run_task_pool loss run_synthetic_loss_ablation.py "${LOSS_ROOT}" 8 \
        "${LOSS_TASKS}" "${mode}" --source-root "${SOURCE_ROOT}" --output-root "${LOSS_ROOT}"
}

run_baselines() {
    local mode="$1"
    run_task_pool baselines run_synthetic_joint_baselines.py "${BASELINE_ROOT}" 12 \
        "${BASELINE_TASKS}" "${mode}" --source-root "${SOURCE_ROOT}" --output-root "${BASELINE_ROOT}"
}

audit_rng() {
    require_file "${SOURCE_ROOT}/experiment_manifest.json"
    if [[ -f "${RNG_AUDIT_ROOT}/audit_manifest.json" ]]; then
        echo "[audit-rng] reusing completed audit: ${RNG_AUDIT_ROOT}"
        return
    fi
    if [[ -e "${RNG_AUDIT_ROOT}" ]]; then
        echo "RNG audit directory exists without audit_manifest.json: ${RNG_AUDIT_ROOT}" >&2
        exit 2
    fi
    mkdir -p "$(dirname "${RNG_AUDIT_ROOT}")"
    CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -u analyses/audit_synthetic_controlled_rng.py \
        --run-root "${SOURCE_ROOT}" --output-dir "${RNG_AUDIT_ROOT}"
}

analysis_output_ready_or_absent() {
    local output="$1"
    local manifest_name="$2"
    if [[ -f "${output}/${manifest_name}" ]]; then
        echo "[analyze] reusing completed output: ${output}"
        return 1
    fi
    if [[ -e "${output}" ]]; then
        echo "Analysis directory exists but is incomplete: ${output}" >&2
        echo "Inspect it or choose another ANALYSIS_TAG." >&2
        exit 2
    fi
    return 0
}

run_analyses() {
    local controlled_output="${ANALYSIS_ROOT}/controlled_and_loss"
    local baseline_output="${ANALYSIS_ROOT}/joint_baselines"
    local correction_output="${ANALYSIS_ROOT}/correction_interventions"
    mkdir -p "${ANALYSIS_ROOT}"

    if analysis_output_ready_or_absent "${controlled_output}" analysis_manifest.json; then
        CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -u analyses/analyze_synthetic_controlled_studies.py \
            --source-root "${SOURCE_ROOT}" --loss-root "${LOSS_ROOT}" \
            --output-dir "${controlled_output}"
    fi
    if analysis_output_ready_or_absent "${baseline_output}" analysis_manifest.json; then
        CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -u analyses/analyze_synthetic_joint_baselines.py \
            --source-root "${SOURCE_ROOT}" --baseline-root "${BASELINE_ROOT}" \
            --output-dir "${baseline_output}"
    fi
    if analysis_output_ready_or_absent "${correction_output}" analysis_manifest.json; then
        CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -u analyses/analyze_synthetic_correction_interventions.py \
            --run-root "${SOURCE_ROOT}" --output-dir "${correction_output}" \
            --require-complete
    fi
}

print_status() {
    "${PYTHON_BIN}" - "${SOURCE_ROOT}" "${LOSS_ROOT}" "${BASELINE_ROOT}" <<'PY'
import json
from collections import Counter
from pathlib import Path
import sys

for label, root_text in zip(("controlled", "loss", "baselines"), sys.argv[1:]):
    root = Path(root_text)
    manifest = root / "experiment_manifest.json"
    print(f"\n[{label}] {root}")
    if not manifest.is_file():
        print("  not prepared")
        continue
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    for task in plan.get("tasks", []):
        status_path = Path(task["root"]) / "execution_status.json"
        if status_path.is_file():
            try:
                state = json.loads(status_path.read_text(encoding="utf-8"))
                status = str(state.get("status", "unknown"))
            except Exception as exc:
                status = f"invalid_status_json:{type(exc).__name__}"
        else:
            status = "not_started"
        counts[status] += 1
        print(f"  {int(task['index']):02d}  {status:22s}  {task['task_id']}")
    print("  totals:", dict(sorted(counts.items())))
PY
}

lock_scope_for_action() {
    case "${ACTION}" in
        train-controlled|resume-controlled) echo "controlled" ;;
        train-loss|resume-loss) echo "loss" ;;
        train-baselines|resume-baselines) echo "baselines" ;;
        prepare) echo "prepare" ;;
        audit-rng) echo "rng-audit" ;;
        analyze) echo "analysis" ;;
        train-all|resume-all|full) echo "aggregate" ;;
        *) echo "${ACTION}" ;;
    esac
}

acquire_action_lock() {
    if ! command -v flock >/dev/null 2>&1; then
        echo "flock is required to prevent duplicate family launchers" >&2
        exit 2
    fi
    local scope
    scope="$(lock_scope_for_action)"
    mkdir -p "${SYNTHETIC_RUN_BASE}"
    exec 9>"${SYNTHETIC_RUN_BASE}/.server_${scope}.lock"
    if ! flock -n 9; then
        echo "Another '${scope}' launcher is active; duplicate family launch refused." >&2
        exit 3
    fi
    echo "Launcher lock:      ${scope} (other experiment families remain runnable)"
}

validate_boolean CONTINUE_ON_FAILURE "${CONTINUE_ON_FAILURE}"

case "${ACTION}" in
    help|-h|--help)
        usage
        exit 0
        ;;
    status)
        print_status
        exit 0
        ;;
    prepare|audit-rng|train-controlled|train-loss|train-baselines|train-all|\
    resume-controlled|resume-loss|resume-baselines|resume-all|analyze|full)
        ;;
    *)
        echo "Unknown action: ${ACTION}" >&2
        usage >&2
        exit 2
        ;;
esac

acquire_action_lock
validate_environment
print_run_contract

case "${ACTION}" in
    prepare)
        prepare_campaigns
        ;;
    audit-rng)
        audit_rng
        ;;
    train-controlled)
        parse_gpu_ids; validate_gpus; run_controlled fresh
        ;;
    train-loss)
        parse_gpu_ids; validate_gpus; run_loss fresh
        ;;
    train-baselines)
        parse_gpu_ids; validate_gpus; run_baselines fresh
        ;;
    train-all)
        parse_gpu_ids; validate_gpus
        run_controlled fresh
        run_loss fresh
        run_baselines fresh
        ;;
    resume-controlled)
        parse_gpu_ids; validate_gpus; run_controlled resume
        ;;
    resume-loss)
        parse_gpu_ids; validate_gpus; run_loss resume
        ;;
    resume-baselines)
        parse_gpu_ids; validate_gpus; run_baselines resume
        ;;
    resume-all)
        parse_gpu_ids; validate_gpus
        run_controlled resume
        run_loss resume
        run_baselines resume
        ;;
    analyze)
        run_analyses
        ;;
    full)
        prepare_campaigns
        audit_rng
        parse_gpu_ids
        validate_gpus
        run_controlled resume
        run_loss resume
        run_baselines resume
        run_analyses
        ;;
esac

echo "Action '${ACTION}' completed successfully."
