#!/bin/bash
# Resources are explicit sbatch arguments emitted by campaign_slurm.py.
set -euo pipefail
PROJECT_DIR="$1"
VENV_PATH="$2"
MAPPING="$3"
MAPPING_SHA="$4"
cd "$PROJECT_DIR"
if [[ "${LOAD_PYTHON_MODULE:-1}" == 1 ]]; then module load python/3.11; fi
source "$VENV_PATH/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
# Never assign CUDA_VISIBLE_DEVICES. srun owns device binding/visibility.
exec srun --ntasks=1 --gpus-per-task=1 "$VENV_PATH/bin/python" \
    "$PROJECT_DIR/campaign_slurm.py" worker --mapping "$MAPPING" \
    --mapping-sha256 "$MAPPING_SHA" --array-index "${SLURM_ARRAY_TASK_ID:?Missing array index}"
