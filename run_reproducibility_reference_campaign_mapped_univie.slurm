#!/bin/bash
# Resource options are resolved by the submission adapter, not shell variables
# in SBATCH directives. One mapped task per allocated GPU.
set -euo pipefail
PROJECT_DIR="$1"
VENV_PATH="$2"
MAPPING="$3"
MAPPING_SHA="$4"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/Utils/univie_campaign_environment.sh"
univie_campaign_load_module
# Workers use exactly the venv recorded at submission, without rediscovery.
univie_campaign_activate_venv "$VENV_PATH" >&2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
# Preserve scheduler-assigned CUDA visibility, including GPU UUIDs.
exec srun --ntasks=1 --gpus-per-task=1 "$VENV_PATH/bin/python" \
    "$PROJECT_DIR/campaign_slurm.py" worker --mapping "$MAPPING" \
    --mapping-sha256 "$MAPPING_SHA" --array-index "${SLURM_ARRAY_TASK_ID:?Missing array index}"
