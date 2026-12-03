#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda is not available in PATH."
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx 'tsfm'; then
  echo "[ERROR] Conda environment 'tsfm' already exists."
  echo "The script will not modify an existing environment."
  echo "Inspect it with: conda activate tsfm"
  exit 2
fi

echo "[1/4] Create the single Conda environment..."
conda env create -f environment.yml

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tsfm

echo "[2/4] Install PyTorch with CUDA 12.8 runtime..."
python -m pip install --no-cache-dir \
  torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128

echo "[3/4] Install project and baseline model adapters..."
python -m pip install --no-cache-dir -e ".[models]"

echo "[4/4] Check dependencies and CUDA..."
python -m pip check
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {p.total_memory / 1024**3:.2f} GiB")
PY

echo "[DONE] Environment tsfm created."
