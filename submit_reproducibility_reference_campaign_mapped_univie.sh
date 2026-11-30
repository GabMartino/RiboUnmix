#!/bin/bash
# Mapped campaign submission; preserves the earlier frozen UNIVIE wrappers.
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$PROJECT_DIR"
PROJECT_DIR="$PWD"
source "$PROJECT_DIR/Utils/univie_campaign_environment.sh"
univie_campaign_load_module
# Selection activates the chosen venv before invoking its Python executable.
univie_campaign_select_venv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$UNIVIE_VENV_PATH/bin/python" "$PROJECT_DIR/campaign_slurm.py" submit --site univie "$@"
