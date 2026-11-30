#!/bin/bash
#SBATCH --job-name=icml_paper_export
#SBATCH --account=project_465003516
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/icml_paper_export_%j.out
#SBATCH --error=slurm_logs/icml_paper_export_%j.err

# LUMI-C (CPU-only, zero GPU billing) paper-bundle exporter.
# Evaluates all completed tasks across icml_ablations_{balanced,mixed_depth,replica_imbalance}_full_b32_seed42
# (plus optional main/multi-seed campaigns & results_competitors) directly on LUMI scratch and writes
# a compact (<40 MB) folder + .tar.gz of precomputed CSVs, JSONs, and zstd per-gene metrics so you
# never need to download >200 GB of raw checkpoints or codon-level predictions to your laptop.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_DIR}"

SCRATCH_ROOT="${SCRATCH_ROOT:-/pfs/lustrep1/scratch/project_465003516/${USER:-user}}"
COMPETITORS_DIR="${COMPETITORS_DIR:-${PROJECT_DIR}/results_competitors}"
EXPORT_DIR="${EXPORT_DIR:-${SCRATCH_ROOT}/lumi_paper_export}"
WITH_POSTPROC="${WITH_POSTPROC:-1}"
POSTPROC_ARMS="${POSTPROC_ARMS:-}"
FAST_PCC_ONLY="${FAST_PCC_ONLY:-0}"
SKIP_BOOTSTRAP="${SKIP_BOOTSTRAP:-0}"
NO_PARQUET="${NO_PARQUET:-0}"
EXTRA_CAMPAIGNS="${EXTRA_CAMPAIGNS:-}"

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
mkdir -p slurm_logs "${EXPORT_DIR}"

run_in_container() {
    singularity exec \
        -B /pfs:/pfs \
        -B /scratch:/scratch \
        -B /projappl:/projappl \
        -B /flash:/flash \
        -B "${PROJECT_DIR}:${PROJECT_DIR}" \
        -B "${EXPORT_DIR}:${EXPORT_DIR}" \
        "${SIF_IMAGE}" \
        bash -c "source '${PROJECT_DIR}/${VENV_DIR}/bin/activate' && cd '${PROJECT_DIR}' && $*"
}

if [ -f "${COMPETITORS_DIR}/experiment_manifest.json" ]; then
    echo "[LUMI Export] Refreshing external competitor analysis in ${COMPETITORS_DIR}..."
    run_in_container "python3 -u run_competitors_tier1_tier2.py --output-root '${COMPETITORS_DIR}' --analyze --cpu" || true
fi

ARGS="--scratch-root '${SCRATCH_ROOT}' --competitors-dir '${COMPETITORS_DIR}' --output-dir '${EXPORT_DIR}' --workers ${SLURM_CPUS_PER_TASK:-32} --tarball"
if [ "${WITH_POSTPROC}" = "1" ]; then
    ARGS="${ARGS} --with-postprocessing"
    if [ -n "${POSTPROC_ARMS}" ]; then
        ARGS="${ARGS} --postproc-arms '${POSTPROC_ARMS}'"
    fi
fi
if [ "${FAST_PCC_ONLY}" = "1" ]; then
    ARGS="${ARGS} --fast-pcc-only"
fi
if [ "${SKIP_BOOTSTRAP}" = "1" ]; then
    ARGS="${ARGS} --skip-bootstrap"
fi
if [ "${NO_PARQUET}" = "1" ]; then
    ARGS="${ARGS} --no-per-gene-parquet"
fi
if [ -n "${EXTRA_CAMPAIGNS}" ]; then
    IFS=',' read -r -a EC_ARR <<< "${EXTRA_CAMPAIGNS}"
    for item in "${EC_ARR[@]}"; do
        [ -n "${item}" ] && ARGS="${ARGS} --campaign '${item}'"
    done
fi

echo "[LUMI Export] Running compact paper-bundle exporter into ${EXPORT_DIR}..."
run_in_container "python3 -u analyses/export_lumi_paper_bundle.py ${ARGS}"
echo "[LUMI Export] Finished. Download only ${EXPORT_DIR}.tar.gz to your laptop."
