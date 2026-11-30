#!/bin/bash
set -euo pipefail

# Submit Tier 1 & Tier 2 External Competitor Baselines on LUMI-G (standard-g / small-g)
# (Choros, Choros->BiGRU, Codon-ComBat, Riboclette-Cond, Riboformer).
#
# Campaign structure (config/experiment_designs/competitors_tier1_tier2_tasep.yaml):
#   - 3 campaigns (balanced, imbalanced, mixed_depth) x 5 panels x 3 depths = 45 cells
#   - 6 tasks per cell:
#       1. tier1_glm         (Choros GLM + Codon-ComBat NB2-BatchGLM)
#       2. choros_to_bigru   (Two-stage Choros -> matched 2-layer BiGRU)
#       3. riboclette_cond   (Riboclette shared BiGRU trunk + condition Delta-branch)
#       4. riboformer_anchor (Riboformer cross-replicate translation into best-QC library d*)
#       5. riboformer_pool   (Riboformer cross-replicate translation into pooled counts)
#       6. riboformer_seqonly(Riboformer sequence-only ablation)
#   - PRESET=all45 : 270 tasks -> up to 34 packed 8-GCD array slots (0-33)
#   - PRESET=core9 :  54 tasks -> up to  7 packed 8-GCD array slots (0-6)
#
# Wall-time limits on LUMI-G:
#   - standard-g max wall-time is 2-00:00:00 (48h)
#   - small-g    max wall-time is 3-00:00:00 (72h)
# All trainers save per-epoch atomic checkpoints and automatically resume from
# `last_*.pt` or existing `best_*.pt` checkpoints unless forced.
#
# All outputs go strictly to OUTPUT_ROOT (default: ${PROJECT_DIR}/results_competitors).

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${PROJECT_DIR}"

SLURM_SCRIPT="${SLURM_SCRIPT:-run_competitors_tier1_tier2_lumi.slurm}"
DESIGN="${DESIGN:-config/experiment_designs/competitors_tier1_tier2_tasep.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/results_competitors}"
BALANCED_CAPTURE_ROOT="${BALANCED_CAPTURE_ROOT:-Datasets/Synthetic_realistic_tasep_capture_data}"
IMBALANCED_CAPTURE_ROOT="${IMBALANCED_CAPTURE_ROOT:-Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data}"

PARTITION="${PARTITION:-standard-g}"
ACCOUNT="${ACCOUNT:-project_465003516}"
PREPARE_PARTITION="${PREPARE_PARTITION:-small-g}"
PREPARE_TIME="${PREPARE_TIME:-04:00:00}"
if [ -z "${TRAIN_TIME:-}" ]; then
    if [ "${PARTITION}" = "small-g" ]; then
        TRAIN_TIME="3-00:00:00"
    else
        TRAIN_TIME="2-00:00:00"
    fi
fi
ANALYZE_TIME="${ANALYZE_TIME:-04:00:00}"

PRESET="${PRESET:-all45}"
TIER="${TIER:-all}"
CAMPAIGNS="${CAMPAIGNS:-}"
PANELS="${PANELS:-}"
DEPTHS="${DEPTHS:-}"
METHODS="${METHODS:-}"
PENDING_ONLY="${PENDING_ONLY:-0}"
PACK_BY_RUNTIME="${PACK_BY_RUNTIME:-1}"

FORCE_PREPARE="${FORCE_PREPARE:-0}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
SKIP_ANALYZE="${SKIP_ANALYZE:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [ ! -f "${SLURM_SCRIPT}" ]; then
    echo "ERROR: SLURM script not found: ${SLURM_SCRIPT}" >&2
    exit 1
fi
if [ ! -f "${DESIGN}" ]; then
    echo "ERROR: Experiment design YAML not found: ${DESIGN}" >&2
    exit 1
fi

mkdir -p slurm_logs "${OUTPUT_ROOT}"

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

is_prepared_ready() {
    [ -f "${OUTPUT_ROOT}/experiment_manifest.json" ] || return 1
    grep -q '"manifest_format": "portable_rel_v2"' "${OUTPUT_ROOT}/experiment_manifest.json" || return 1
    [ -f "${BALANCED_CAPTURE_ROOT}/manifest.json" ] || return 1
    [ -f "${OUTPUT_ROOT}/prepared/balanced/evaluation_truth.parquet" ] || return 1
    [ -f "${OUTPUT_ROOT}/prepared/mixed_depth/evaluation_truth.parquet" ] || return 1
    if needs_imbalanced_campaign; then
        [ -f "${IMBALANCED_CAPTURE_ROOT}/manifest.json" ] || return 1
        [ -f "${OUTPUT_ROOT}/prepared/imbalanced/evaluation_truth.parquet" ] || return 1
    fi
    return 0
}

# Freeze exact filtered task IDs at submission time whenever the portable manifest
# already exists, preventing any race condition between concurrent array slots when
# PENDING_ONLY=1 and allocating only the exact number of 8-GCD nodes required.
TASK_LIST_FILE=""
FROZEN_COUNT=""
if [ "${FORCE_PREPARE}" != "1" ] && [ -f "${OUTPUT_ROOT}/experiment_manifest.json" ]; then
    STAMP="$(date +%Y%m%d_%H%M%S)_$$"
    mkdir -p "${OUTPUT_ROOT}/frozen_task_lists"
    TASK_LIST_FILE="${OUTPUT_ROOT}/frozen_task_lists/tasks_${PRESET}_${STAMP}.txt"
    FROZEN_COUNT=$(python3 - "${OUTPUT_ROOT}" "${PRESET}" "${TIER}" "${CAMPAIGNS}" "${PANELS}" "${DEPTHS}" "${METHODS}" "${PENDING_ONLY}" "${PACK_BY_RUNTIME}" "${TASK_LIST_FILE}" <<'PY'
import json, math, sys
from pathlib import Path

output_root = Path(sys.argv[1])
preset, tier, campaigns, panels, depths, methods, pending_only, pack_rt, out_path = sys.argv[2:11]
pending_flag = pending_only == "1"
pack_flag = pack_rt == "1"

manifest = json.loads((output_root / "experiment_manifest.json").read_text())
camp_set = {x.strip() for x in campaigns.split(",") if x.strip()}
panel_set = {x.strip() for x in panels.split(",") if x.strip()}
depth_set = [float(x.strip()) for x in depths.split(",") if x.strip()]
method_set = {x.strip() for x in methods.split(",") if x.strip()}

camp_rank = {"balanced": 0, "mixed_depth": 1, "imbalanced": 2}
def runtime_bucket(t: dict) -> tuple:
    m = t["method"]
    is_all16 = 1 if t["panel"] == "all_sixteen" else 0
    if m == "tier1_glm":
        b = 0
    elif m == "riboformer_seqonly":
        b = 1
    elif m == "choros_to_bigru":
        b = 2
    elif m == "riboclette_cond" and not is_all16:
        b = 3
    elif m in ("riboformer_anchor", "riboformer_pool") and not is_all16:
        b = 4
    else:
        # Heavy All-16 neural tasks (riboclette_cond, riboformer_anchor, riboformer_pool)
        b = 5
    return (b, camp_rank.get(t["campaign"], 9), float(t["depth"]), t["panel"], m, int(t["index"]))

selected_tasks = []
for t in manifest["tasks"]:
    if preset == "core9" and not t.get("is_core9", False):
        continue
    if tier != "all" and int(t["tier"]) != int(tier):
        continue
    if camp_set and t["campaign"] not in camp_set:
        continue
    if panel_set and t["panel"] not in panel_set:
        continue
    if depth_set and not any(math.isclose(float(t["depth"]), d, rel_tol=1e-6, abs_tol=1e-9) for d in depth_set):
        continue
    if method_set and t["method"] not in method_set:
        continue
    run_rel = t.get("run_rel_dir")
    run_dir = (output_root / run_rel) if run_rel else (output_root / "runs" / t["campaign"] / t["cell_id"] / t["method"])
    if pending_flag and (run_dir / "done.json").is_file():
        continue
    selected_tasks.append(t)

if pack_flag:
    selected_tasks.sort(key=runtime_bucket)

selected = [int(t["index"]) for t in selected_tasks]
Path(out_path).write_text("\n".join(str(i) for i in selected) + ("\n" if selected else ""))
print(len(selected))
PY
    )
    if [ -z "${ARRAY_SPEC:-}" ]; then
        if [ "${FROZEN_COUNT}" -gt 0 ]; then
            MAX_SLOT=$(( (FROZEN_COUNT + 7) / 8 - 1 ))
            ARRAY_SPEC="0-${MAX_SLOT}"
        else
            ARRAY_SPEC="none"
        fi
    fi
elif [ -z "${ARRAY_SPEC:-}" ]; then
    if [ "${PRESET}" = "core9" ]; then
        ARRAY_SPEC="0-6"
    else
        ARRAY_SPEC="0-33"
    fi
fi

echo "=================================================================="
echo "RiboUnmix: Tier 1 & Tier 2 External Competitors LUMI Campaign"
echo "  Project dir  : ${PROJECT_DIR}"
echo "  Design       : ${DESIGN}"
echo "  Output root  : ${OUTPUT_ROOT}"
echo "  Preset / Tier: ${PRESET} / tier=${TIER} (pending_only=${PENDING_ONLY})"
echo "  Partition    : ${PARTITION} (train wall-time: ${TRAIN_TIME})"
echo "  Prep/Analyze : ${PREPARE_PARTITION} (${PREPARE_TIME} / ${ANALYZE_TIME})"
echo "  Account      : ${ACCOUNT}"
if [ -n "${FROZEN_COUNT}" ]; then
    echo "  Frozen tasks : ${FROZEN_COUNT} -> ${TASK_LIST_FILE}"
fi
echo "  Array spec   : ${ARRAY_SPEC} (8 tasks per LUMI-G node)"
echo "=================================================================="

EXPORT_VARS="ALL,PROJECT_DIR=${PROJECT_DIR},DESIGN=${DESIGN},OUTPUT_ROOT=${OUTPUT_ROOT},BALANCED_CAPTURE_ROOT=${BALANCED_CAPTURE_ROOT},IMBALANCED_CAPTURE_ROOT=${IMBALANCED_CAPTURE_ROOT},PRESET=${PRESET},TIER=${TIER},CAMPAIGNS=${CAMPAIGNS},PANELS=${PANELS},DEPTHS=${DEPTHS},METHODS=${METHODS},PENDING_ONLY=${PENDING_ONLY},TASK_LIST_FILE=${TASK_LIST_FILE}"

if [ "${DRY_RUN}" = "1" ]; then
    echo "[DRY RUN] Would submit Stage 1 (prepare), Stage 2 (array ${ARRAY_SPEC}, time ${TRAIN_TIME}), Stage 3 (analyze)."
    exit 0
fi

PREP_DEP=""
if [ "${FORCE_PREPARE}" != "1" ] && { [ "${SKIP_PREPARE}" = "1" ] || is_prepared_ready; }; then
    echo "[Stage 1] Skipping prepare (portable manifest, prepared metadata, and capture datasets verified)."
else
    PREP_JOB_ID=$(sbatch --parsable \
        --account="${ACCOUNT}" \
        --partition="${PREPARE_PARTITION}" \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=7 \
        --gpus-per-node=1 \
        --mem=60G \
        --time="${PREPARE_TIME}" \
        --job-name="comp_t12_prep" \
        --output="slurm_logs/competitors_t12_prep_%j.out" \
        --error="slurm_logs/competitors_t12_prep_%j.err" \
        --export="${EXPORT_VARS},STAGE=prepare" \
        "${SLURM_SCRIPT}")
    echo "[Stage 1] Submitted prepare job: ${PREP_JOB_ID}"
    PREP_DEP="--dependency=afterok:${PREP_JOB_ID}"
fi

ANALYZE_DEP=""
if [ "${ARRAY_SPEC}" = "none" ]; then
    echo "[Stage 2] All matching tasks are already completed (0 pending). Skipping GPU training array."
else
    TRAIN_CMD=(
        sbatch --parsable
        --account="${ACCOUNT}"
        --partition="${PARTITION}"
        --nodes=1
        --ntasks=1
        --cpus-per-task=56
        --gpus-per-node=8
        --mem=480G
        --time="${TRAIN_TIME}"
        --array="${ARRAY_SPEC}"
        --job-name="comp_t12_run"
        --output="slurm_logs/competitors_t12_run_%A_%a.out"
        --error="slurm_logs/competitors_t12_run_%A_%a.err"
        --export="${EXPORT_VARS},STAGE=run"
    )
    if [ -n "${PREP_DEP}" ]; then
        TRAIN_CMD+=("${PREP_DEP}")
    fi
    TRAIN_CMD+=("${SLURM_SCRIPT}")

    ARRAY_JOB_ID=$("${TRAIN_CMD[@]}")
    echo "[Stage 2] Submitted 8-GCD packed competitor array job: ${ARRAY_JOB_ID} (array=${ARRAY_SPEC}, time=${TRAIN_TIME})"
    ANALYZE_DEP="--dependency=afterany:${ARRAY_JOB_ID}"
fi

if [ "${SKIP_ANALYZE}" != "1" ]; then
    ANALYZE_CMD=(
        sbatch --parsable
        --account="${ACCOUNT}"
        --partition="${PREPARE_PARTITION}"
        --nodes=1
        --ntasks=1
        --cpus-per-task=7
        --gpus-per-node=1
        --mem=60G
        --time="${ANALYZE_TIME}"
        --job-name="comp_t12_eval"
        --output="slurm_logs/competitors_t12_eval_%j.out"
        --error="slurm_logs/competitors_t12_eval_%j.err"
        --export="${EXPORT_VARS},STAGE=analyze"
    )
    if [ -n "${ANALYZE_DEP}" ]; then
        ANALYZE_CMD+=("${ANALYZE_DEP}")
    fi
    ANALYZE_CMD+=("${SLURM_SCRIPT}")
    ANALYZE_JOB_ID=$("${ANALYZE_CMD[@]}")
    echo "[Stage 3] Submitted final evaluator job: ${ANALYZE_JOB_ID}"
fi

echo "Done. Monitor with: squeue -u \$USER"
