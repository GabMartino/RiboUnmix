#!/bin/bash
set -euo pipefail

# Submit the CPU-only LUMI Paper-Bundle Exporter (zero GPU hours).
# Computes all per-gene metrics, observable post-processing readouts, regime-stratified
# summaries, multi-panel mean +/- 95% CIs, paired gene-bootstrap comparisons, and competitor
# CSVs directly on LUMI, packaging everything into a single <40 MB tarball for your laptop.
#
# Examples:
#   ./submit_lumi_paper_export_lumi.sh
#   SCRATCH_ROOT=/pfs/lustrep1/scratch/project_465003516/RiboUnmix/results ./submit_lumi_paper_export_lumi.sh
#   NO_PARQUET=1 ./submit_lumi_paper_export_lumi.sh      # CSV + JSON only (<5 MB!)
#   DRY_RUN=1 ./submit_lumi_paper_export_lumi.sh

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${PROJECT_DIR}"

SLURM_SCRIPT="${SLURM_SCRIPT:-run_lumi_paper_export.slurm}"
ACCOUNT="${ACCOUNT:-project_465003516}"
PARTITION="${PARTITION:-small}"
CPUS="${CPUS:-32}"
MEM="${MEM:-128G}"
TIME_LIMIT="${TIME_LIMIT:-02:00:00}"

if [ -z "${SCRATCH_ROOT:-}" ]; then
    if [ -d "${PROJECT_DIR}/results" ] && [ -n "$(find "${PROJECT_DIR}/results" -maxdepth 2 -name experiment_manifest.json 2>/dev/null | head -n 1)" ]; then
        SCRATCH_ROOT="${PROJECT_DIR}/results"
    else
        SCRATCH_ROOT="/pfs/lustrep1/scratch/project_465003516/${USER:-user}"
    fi
fi

COMPETITORS_DIR="${COMPETITORS_DIR:-${PROJECT_DIR}/results_competitors}"
EXPORT_DIR="${EXPORT_DIR:-${PROJECT_DIR}/lumi_paper_export}"
WITH_POSTPROC="${WITH_POSTPROC:-1}"
POSTPROC_ARMS="${POSTPROC_ARMS:-}"
FAST_PCC_ONLY="${FAST_PCC_ONLY:-0}"
SKIP_BOOTSTRAP="${SKIP_BOOTSTRAP:-0}"
NO_PARQUET="${NO_PARQUET:-0}"
EXTRA_CAMPAIGNS="${EXTRA_CAMPAIGNS:-}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p slurm_logs

echo "=================================================================="
echo "RiboUnmix — LUMI CPU Paper-Bundle Exporter (Compact CSV/JSON/Parquet)"
echo "  Project dir     : ${PROJECT_DIR}"
echo "  Scratch root    : ${SCRATCH_ROOT}"
echo "  Competitors dir : ${COMPETITORS_DIR}"
echo "  Export dir      : ${EXPORT_DIR} (+ .tar.gz)"
echo "  Post-processing : ${WITH_POSTPROC} (arms=${POSTPROC_ARMS:-anchors})"
echo "  Partition/CPUs  : ${PARTITION} / ${CPUS} CPUs / ${MEM} / ${TIME_LIMIT}"
echo "=================================================================="

EXPORT_VARS="ALL,PROJECT_DIR=${PROJECT_DIR},SCRATCH_ROOT=${SCRATCH_ROOT},COMPETITORS_DIR=${COMPETITORS_DIR},EXPORT_DIR=${EXPORT_DIR},WITH_POSTPROC=${WITH_POSTPROC},POSTPROC_ARMS=${POSTPROC_ARMS},FAST_PCC_ONLY=${FAST_PCC_ONLY},SKIP_BOOTSTRAP=${SKIP_BOOTSTRAP},NO_PARQUET=${NO_PARQUET},EXTRA_CAMPAIGNS=${EXTRA_CAMPAIGNS}"

if [ "${DRY_RUN}" = "1" ]; then
    echo "[DRY RUN] Would submit ${SLURM_SCRIPT} to partition=${PARTITION}."
    exit 0
fi

JOB_ID=$(sbatch --parsable \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="${CPUS}" \
    --mem="${MEM}" \
    --time="${TIME_LIMIT}" \
    --export="${EXPORT_VARS}" \
    "${SLURM_SCRIPT}")

echo "Submitted LUMI export job: ${JOB_ID}"
echo "Monitor with: squeue -j ${JOB_ID}"
echo "Once finished, copy ONLY the compact tarball to your laptop:"
echo "  scp lumi:${EXPORT_DIR}.tar.gz ./"
echo "Then regenerate all paper tables & HTML reports locally without raw results/:"
echo "  tar -xzf $(basename "${EXPORT_DIR}").tar.gz"
echo "  .venv/bin/python analyses/evaluate_icml_new_ablations.py --from-export $(basename "${EXPORT_DIR}")"
