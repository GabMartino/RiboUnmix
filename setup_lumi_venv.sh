#!/usr/bin/env bash
# ==============================================================================
# Idempotent LUMI Virtualenv Setup / Repair Script (.venv-lumi)
#
# Installs all RiboUnmix runtime packages (including hydra-core, omegaconf,
# lightning, tensorboard, pyarrow, pandas, scipy, matplotlib, seaborn, PyYAML,
# tqdm, psutil, torchmetrics, Pillow) inside the LUMI ROCm PyTorch Singularity
# container while STRICTLY preserving the container's ROCm PyTorch & NumPy!
#
# Usage on LUMI login node (has internet access for PyPI):
#   ./setup_lumi_venv.sh
#
# Optional overrides:
#   VENV_DIR=/path/to/.venv-lumi ./setup_lumi_venv.sh
#   RECREATE=1 ./setup_lumi_venv.sh
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

SIF_IMAGE="${SIF_IMAGE:-/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif}"
VENV_DIR="${VENV_DIR:-.venv-lumi}"
RECREATE="${RECREATE:-0}"

if [[ "${VENV_DIR}" = /* ]]; then
    VENV_PATH="${VENV_DIR}"
else
    VENV_PATH="${PROJECT_DIR}/${VENV_DIR}"
fi

if [[ ! -f "${SIF_IMAGE}" ]]; then
    echo "ERROR: Singularity image not found at ${SIF_IMAGE}" >&2
    exit 1
fi
if ! command -v singularity >/dev/null 2>&1; then
    echo "ERROR: singularity command not found in PATH." >&2
    exit 1
fi

BIND_ARGS=()
for mp in /pfs /scratch /projappl /flash; do
    if [[ -d "${mp}" ]]; then
        BIND_ARGS+=(-B "${mp}:${mp}")
    fi
done
BIND_ARGS+=(-B "${PROJECT_DIR}:${PROJECT_DIR}")
if [[ "${VENV_PATH}" != "${PROJECT_DIR}"/* ]]; then
    mkdir -p "$(dirname "${VENV_PATH}")"
    BIND_ARGS+=(-B "$(dirname "${VENV_PATH}"):$(dirname "${VENV_PATH}")")
fi

if [[ "${RECREATE}" == "1" && -d "${VENV_PATH}" ]]; then
    echo "[LUMI Setup] RECREATE=1: removing existing ${VENV_PATH}..."
    rm -rf "${VENV_PATH}"
fi

echo "=================================================================="
echo "[LUMI Setup] Installing / repairing Python packages in ${VENV_PATH}"
echo "  Container : ${SIF_IMAGE}"
echo "  Project   : ${PROJECT_DIR}"
echo "=================================================================="

singularity exec "${BIND_ARGS[@]}" "${SIF_IMAGE}" bash -euo pipefail -c '
VENV_PATH="$1"

if [[ ! -f "${VENV_PATH}/bin/activate" ]]; then
    echo "[LUMI Setup] Creating --system-site-packages venv at ${VENV_PATH}..."
    python3 -m venv --system-site-packages "${VENV_PATH}"
fi

source "${VENV_PATH}/bin/activate"
export VIRTUAL_ENV="${VENV_PATH}"
export PATH="${VENV_PATH}/bin:${PATH}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Lock container-provided ROCm torch & numpy via a pip constraint file so pip
# NEVER downloads CUDA torch wheels or breaks container binary ABIs.
CONSTRAINTS="$(mktemp /tmp/lumi_pip_constraints_XXXXXX.txt)"
trap "rm -f \"${CONSTRAINTS}\"" EXIT

python3 - <<PY > "${CONSTRAINTS}"
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "numpy"):
    try:
        ver = md.version(pkg)
        print(f"{pkg}=={ver}")
    except md.PackageNotFoundError:
        pass
PY

echo "[LUMI Setup] Locked container packages:"
cat "${CONSTRAINTS}"

# Install only packages missing (or upgrade safely under container constraints)
PACKAGES=(
    "hydra-core>=1.3.2,<1.4"
    "omegaconf>=2.3.0,<2.4"
    "lightning>=2.4,<2.7"
    "torchmetrics>=1.4,<2.0"
    "tensorboard>=2.17"
    "pyarrow>=16.0"
    "pandas>=2.2"
    "scipy>=1.13"
    "matplotlib>=3.8"
    "seaborn>=0.13"
    "PyYAML>=6.0"
    "psutil>=5.9"
    "tqdm>=4.66"
    "Pillow>=10.0"
)

echo "[LUMI Setup] Running pip install under container constraints..."
python3 -m pip install --no-cache-dir -c "${CONSTRAINTS}" "${PACKAGES[@]}"

echo "[LUMI Setup] Verifying all imports & ROCm torch integrity..."
python3 - <<PY
import importlib
import torch

print("  python :", __import__("sys").executable)
print("  torch  :", torch.__version__, "->", torch.__file__)
print("  HIP/ROCm:", getattr(torch.version, "hip", None))
assert "/.venv-lumi/" not in torch.__file__, (
    f"ERROR: torch was accidentally installed into venv ({torch.__file__}) instead of container ROCm torch!"
)

required = [
    "hydra",
    "omegaconf",
    "lightning",
    "torchmetrics",
    "tensorboard",
    "pyarrow",
    "pandas",
    "numpy",
    "scipy",
    "matplotlib",
    "seaborn",
    "yaml",
    "psutil",
    "tqdm",
    "PIL",
]
for mod in required:
    m = importlib.import_module(mod)
    ver = getattr(m, "__version__", "loaded")
    print(f"  OK {mod:14s} -> {ver}")
print("[LUMI Setup] ALL packages verified cleanly!")
PY
' _ "${VENV_PATH}"
