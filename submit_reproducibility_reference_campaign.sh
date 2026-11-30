#!/bin/bash
# Environment convention from the Leonardo panel launchers.
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$PROJECT_DIR"
if [[ "${LOAD_PYTHON_MODULE:-1}" == 1 ]]; then module load python/3.11; fi
if [[ -z "${VENV_PATH:-}" ]]; then
    if [[ -f "$PROJECT_DIR/.venv/bin/activate" ]]; then VENV_PATH="$PROJECT_DIR/.venv";
    else VENV_PATH="$PROJECT_DIR/../venvs/queuing_ribo_venv"; fi
fi
source "$VENV_PATH/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$VENV_PATH/bin/python" "$PROJECT_DIR/campaign_slurm.py" submit "$@"
