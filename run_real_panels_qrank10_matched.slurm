#!/bin/bash
# Leonardo: eight independent one-GPU jobs; same design as UNIVIE.
#SBATCH --job-name=panels_eq_qrank10
#SBATCH --exclude=dgx1
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --account=euhpc_d35_089
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-7%4
#SBATCH --output=job_%A_%a_panels_qrank10.out
#SBATCH --error=job_%A_%a_panels_qrank10.err

set -euo pipefail
if [[ "${LOAD_PYTHON_MODULE:-1}" == "1" ]]; then
    module load python/3.11
fi
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${VENV_PATH:-${PWD}/.venv}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${PWD}/results/panels_matched_equal_vs_qrank10_seed42_v1}"
# Default: bundled design metadata; the old results directory is not required.
REFERENCE_ARGS=()
if [[ -n "${REFERENCE_DESIGN_ROOT:-}" ]]; then
    REFERENCE_ARGS+=(--reference-design-root "${REFERENCE_DESIGN_ROOT}")
fi
if [[ -n "${REFERENCE_DESIGN_MANIFEST:-}" ]]; then
    REFERENCE_ARGS+=(--reference-design-manifest "${REFERENCE_DESIGN_MANIFEST}")
fi
srun --ntasks=1 python -u run_real_panels_qrank10_matched.py \
    --output-root "${EXPERIMENT_ROOT}" \
    "${REFERENCE_ARGS[@]}" \
    --task-index "${SLURM_ARRAY_TASK_ID}"
