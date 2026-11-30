#!/usr/bin/env bash
# One jointly trained multi-dataset model per GPU process.
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-${SCRIPT_DIR}}"
cd "${PROJECT_DIR}"
PROJECT_DIR="$PWD"
PYTHON_BIN="${PYTHON_BIN:-${VENV_PATH:-${PROJECT_DIR}/.venv}/bin/python}"
CAPTURE_RUN_ROOT="${CAPTURE_RUN_ROOT:-${PROJECT_DIR}/results/synthetic_capture_seed42_fixedalpha}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
CAPTURE_TASKS="${CAPTURE_TASKS:-all}"
ACTION="${1:-status}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1

prepare() {
    local -a args=(--prepare --output-root "${CAPTURE_RUN_ROOT}")
    [[ -z "${CAPTURE_PANELS:-}" ]] || args+=(--panels "${CAPTURE_PANELS}")
    [[ -z "${CAPTURE_DEPTHS:-}" ]] || args+=(--depths "${CAPTURE_DEPTHS}")
    [[ -z "${CAPTURE_ARMS:-}" ]] || args+=(--arms "${CAPTURE_ARMS}")
    "${PYTHON_BIN}" run_synthetic_capture_experiments.py "${args[@]}"
}

analyze() {
    local tag="${ANALYSIS_TAG:-$(date -u +%Y%m%d_%H%M%S)}"
    "${PYTHON_BIN}" analyses/analyze_synthetic_capture_experiments.py \
        --source-root "${CAPTURE_RUN_ROOT}" --output-dir "${CAPTURE_RUN_ROOT}/analyses/${tag}"
}

declare -a WORKERS=()
stop_workers() {
    local pid
    for pid in "${WORKERS[@]}"; do kill -TERM "${pid}" 2>/dev/null || true; done
    wait || true
}

train() {
    [[ -f "${CAPTURE_RUN_ROOT}/experiment_manifest.json" ]] || { echo "Run prepare first" >&2; return 2; }
    exec 9>"${CAPTURE_RUN_ROOT}/server_launcher.lock"
    flock -n 9 || { echo "A server launcher is already running for this root" >&2; return 3; }
    local -a gpus=()
    IFS=',' read -r -a gpus <<< "${GPU_IDS}"
    local gpu
    declare -A seen=()
    for gpu in "${gpus[@]}"; do
        [[ "${gpu}" =~ ^[0-9]+$ && -z "${seen[${gpu}]:-}" ]] || { echo "GPU_IDS must be distinct integer GPU IDs" >&2; return 2; }
        seen["${gpu}"]=1
    done
    (( ${#gpus[@]} > 0 )) || return 2
    mkdir -p "${CAPTURE_RUN_ROOT}/server_logs"
    local selection="${CAPTURE_RUN_ROOT}/server_logs/selected_tasks.txt"
    "${PYTHON_BIN}" - "${CAPTURE_RUN_ROOT}" "${CAPTURE_TASKS}" > "${selection}" <<'PY'
import json,sys
from pathlib import Path
root,selector=Path(sys.argv[1]),sys.argv[2]
plan=json.loads((root/'experiment_manifest.json').read_text())
if plan['smoke_only']:raise SystemExit('Smoke preparation cannot train')
if selector=='all':indices=list(range(len(plan['tasks'])))
else:
    indices=[]
    for item in selector.split(','):
        if '-' in item:
            left,right=map(int,item.split('-'))
            if right<left:raise SystemExit('Descending task range')
            indices.extend(range(left,right+1))
        else:indices.append(int(item))
if not indices or len(indices)!=len(set(indices)) or any(i<0 or i>=len(plan['tasks']) for i in indices):
    raise SystemExit('Invalid or duplicate task indices')
for i in indices:print(i)
PY
    local -a indices=()
    mapfile -t indices < "${selection}"
    local slot index pid failed=0
    local stamp="$(date -u +%Y%m%d_%H%M%S)"
    trap 'stop_workers; exit 130' INT TERM
    for slot in "${!gpus[@]}"; do
        (
            exec 9>&-
            trap '[[ -z "${task_pid:-}" ]] || kill -TERM "${task_pid}" 2>/dev/null; wait || true; exit 130' INT TERM
            for index in "${!indices[@]}"; do
                (( index % ${#gpus[@]} == slot )) || continue
                echo "GPU ${gpus[slot]}: task ${indices[index]}"
                CUDA_VISIBLE_DEVICES="${gpus[slot]}" "${PYTHON_BIN}" run_synthetic_capture_experiments.py \
                    --output-root "${CAPTURE_RUN_ROOT}" --resume-task "${indices[index]}" &
                task_pid=$!
                wait "${task_pid}"
                task_pid=""
            done
        ) > "${CAPTURE_RUN_ROOT}/server_logs/gpu_${gpus[slot]}_${stamp}.log" 2>&1 &
        WORKERS+=("$!")
    done
    for pid in "${WORKERS[@]}"; do wait "${pid}" || failed=1; done
    trap - INT TERM
    (( failed == 0 )) || { echo "A worker failed; inspect server_logs and task train_attempt logs" >&2; return 1; }
}

case "${ACTION}" in
    prepare) prepare ;;
    run|resume) train ;;
    analyze) analyze ;;
    full) prepare; train; analyze ;;
    status) "${PYTHON_BIN}" run_synthetic_capture_experiments.py --output-root "${CAPTURE_RUN_ROOT}" --status ;;
    help|--help|-h)
        cat <<'EOF'
Usage: bash run_synthetic_capture_experiments_server.sh prepare|run|resume|analyze|full|status

The default plan has 24 fits. EACH fit jointly uses FOUR datasets; one fit
runs on one GPU. GPU_IDS=0,1 runs two independent fits concurrently.
run/resume both verify and skip completed tasks or require full-state resume.
Preparation never resamples counts. No GPU training occurs during prepare.

Settings: PYTHON_BIN, CAPTURE_RUN_ROOT, GPU_IDS, CAPTURE_TASKS (all, 0-3,6),
CAPTURE_PANELS, CAPTURE_DEPTHS, CAPTURE_ARMS, ANALYSIS_TAG.
Panel/depth/arm settings are frozen during preparation; choose a new root
for changes. Use the Python --dry-run command to inspect the plan first.
EOF
        ;;
    *) echo "Unknown action: ${ACTION}" >&2; exit 2 ;;
esac
