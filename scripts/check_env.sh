#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "========== GPU =========="
nvidia-smi

echo
echo "========== STORAGE =========="
df -h "$HOME" "$HOME/.cache/huggingface" /tmp 2>/dev/null || true

echo
echo "========== PACKAGES / IMPORTS =========="
python - <<'PY'
import importlib
import importlib.metadata as md
import sys
print("Python:", sys.version)
for name in ["torch", "fev", "datasets", "tirex-2", "timesfm", "chronos-forecasting"]:
    try:
        print(f"{name}: {md.version(name)}")
    except md.PackageNotFoundError:
        print(f"{name}: NOT INSTALLED")

import torch
print("torch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {p.total_memory / 1024**3:.2f} GiB")

checks = [
    ("fev", "import fev"),
    ("tirex2", "from tirex2 import load_model, TimeseriesType"),
    ("timesfm3", "from timesfm3 import ModelConfig, TimesFM3Evaluator"),
    ("chronos2", "from chronos import Chronos2Pipeline"),
    ("project", "import tsfm_oos"),
]
for name, code in checks:
    exec(code, {})
    print("[OK]", name)
PY
