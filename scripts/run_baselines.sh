#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tsfm

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"

mkdir -p outputs/baseline_pilot logs
LOG="logs/baseline_pilot_$(date +%Y%m%d_%H%M%S).log"

ARGS=(
  --config configs/experiments/baseline_pilot.yaml
  --context-length "${CONTEXT_LENGTH:-2048}"
  --batch-size "${BATCH_SIZE:-4}"
  --output-dir "${OUTPUT_DIR:-outputs/baseline_pilot}"
)
if [[ -n "${MODELS:-}" ]]; then
  ARGS+=(--models "${MODELS}")
fi

echo "[INFO] HF_HOME=${HF_HOME}"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] Output=${OUTPUT_DIR:-outputs/baseline_pilot}"

nice -n 10 python -m tsfm_oos.evaluation.runner "${ARGS[@]}" 2>&1 | tee "${LOG}"
