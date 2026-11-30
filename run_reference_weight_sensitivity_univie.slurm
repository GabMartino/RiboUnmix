#!/bin/bash
#SBATCH --job-name=ref_sensitivity
#SBATCH --exclude=dgx1
#SBATCH --partition=p_datamining
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --output=job_%A_%a_ref_sensitivity.out
#SBATCH --error=job_%A_%a_ref_sensitivity.err
set -euo pipefail
module load python/3.11
source "${UNIVIE_VENV_PATH:-${HOME}/venvs/queueing_riboai_venv}/bin/activate"
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 RIBOUNMIX_PLOT_TEX=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
SENSITIVITY_ROOT="${SENSITIVITY_ROOT:-${PWD}/results/reference_weight_sensitivity_N114_seed42}"
SOURCE_ROOT="${SOURCE_ROOT:-${PWD}/results/real_exp8_cumulative_qrank10_directionality}"
case "${1:-train}" in
    prepare)
        export CUDA_VISIBLE_DEVICES=""
        srun python -u run_reference_weight_sensitivity.py --source-root "${SOURCE_ROOT}" --output-root "${SENSITIVITY_ROOT}" --seed 42 --sizes 114 --prepare-only
        ;;
    train)
        test -f "${SENSITIVITY_ROOT}/experiment_manifest.json"
        srun python -u run_reference_weight_sensitivity.py --source-root "${SOURCE_ROOT}" --output-root "${SENSITIVITY_ROOT}" --seed 42 --sizes 114 --task-index "${SLURM_ARRAY_TASK_ID:?Submit through submit_reference_weight_sensitivity_univie.sh}" --authorize-training --resume
        ;;
    analyze)
        export CUDA_VISIBLE_DEVICES=""
        srun python -u analyses/analyze_reference_weight_sensitivity.py --experiment-root "${SENSITIVITY_ROOT}"
        ;;
    *) echo 'Expected prepare, train, or analyze.' >&2; exit 2 ;;
esac
