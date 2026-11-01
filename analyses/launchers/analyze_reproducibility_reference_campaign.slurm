#!/bin/bash
# CPU-only: resources and afterok dependencies are explicit sbatch arguments.
set -euo pipefail
PROJECT_DIR="$1"
VENV_PATH="$2"
MAPPING="$3"
MAPPING_SHA="$4"
cd "$PROJECT_DIR"
if [[ "${LOAD_PYTHON_MODULE:-1}" == 1 ]]; then module load python/3.11; fi
source "$VENV_PATH/bin/activate"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec srun --ntasks=1 "$VENV_PATH/bin/python" "$PROJECT_DIR/campaign_slurm.py" \
    analyze --mapping "$MAPPING" --mapping-sha256 "$MAPPING_SHA"
