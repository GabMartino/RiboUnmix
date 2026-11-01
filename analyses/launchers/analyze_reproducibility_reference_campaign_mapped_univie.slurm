#!/bin/bash
# CPU-only dependency job. Defaults follow the existing UNIVIE preparation job.
set -euo pipefail
PROJECT_DIR="$1"
VENV_PATH="$2"
MAPPING="$3"
MAPPING_SHA="$4"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/Utils/univie_campaign_environment.sh"
univie_campaign_load_module
univie_campaign_activate_venv "$VENV_PATH" >&2
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec srun --ntasks=1 "$VENV_PATH/bin/python" "$PROJECT_DIR/campaign_slurm.py" \
    analyze --mapping "$MAPPING" --mapping-sha256 "$MAPPING_SHA"
