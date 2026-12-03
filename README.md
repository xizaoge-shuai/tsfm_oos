# TSFM-OOS: Forecasting Baselines for Out-of-Sequence Observations

This repository is the reproducible experiment scaffold for the TSFM out-of-sequence
observation study. The current release contains the **data/evaluation pipeline and
baseline adapters**. The proposed method is intentionally not implemented in this
baseline bundle.

## Repository layout

```text
tsfm-oos/
├── assets/                  # Figures used in documentation/papers
├── baselines/               # Baseline implementations/adapters
│   ├── classical/           # Last Value, Seasonal Naive
│   └── foundation_models/   # TiRex-2, TimesFM 3.0, Chronos-2
├── configs/                 # Dataset and experiment configurations
│   ├── datasets/
│   └── experiments/
├── data/                    # Data locations; large datasets are not committed
│   ├── raw/
│   ├── processed/
│   └── splits/
├── docs/                    # Protocol, architecture and reproducibility notes
├── experiments/             # Experiment entry points and run notes
├── logs/                    # Runtime logs (ignored by Git)
├── outputs/                 # Predictions and metrics (ignored by Git)
├── reports/                 # Aggregated tables and figures (ignored by Git)
├── scripts/                 # Environment, smoke-test and experiment launchers
├── src/tsfm_oos/             # Shared data/evaluation/runtime package
│   ├── data/
│   ├── evaluation/
│   ├── methods/             # Reserved for the proposed method; not included yet
│   └── utils/
├── tests/
├── .env.example
├── environment.yml
└── pyproject.toml
```

## Baselines included

| Family | Baseline | Implementation |
|---|---|---|
| Classical | Last Value | Local implementation |
| Classical | Seasonal Naive | Local implementation |
| Foundation model | TiRex-2 | Official `tirex2` inference API |
| Foundation model | TimesFM 3.0 | Official `TimesFM3Evaluator` API |
| Foundation model | Chronos-2 | Official `Chronos2Pipeline` API |

The repository contains thin adapters, not copies of upstream model repositories or
weights. Model checkpoints are resolved through their official Hugging Face/model
interfaces and cached outside the Git repository.

## First pilot dataset tasks

The pilot uses three task configurations drawn from the official FEV-Bench task
catalogue (`autogluon/fev_datasets`):

| Task | Horizon | Pilot windows | Target handling |
|---|---:|---:|---|
| ETT_15T | 96 | 5 | Seven target channels, evaluated separately |
| epf_np | 24 | 5 | Target-only; known future covariates withheld |
| hospital_admissions_1W | 13 | 5 | Target-only |

This is a small pilot for validating model interfaces and establishing initial
baseline scores. It is not a full FEV-Bench reproduction.

## Server requirements

The intended environment is Ubuntu with NVIDIA GPUs and a CUDA 12.8-compatible
driver. The current server inspection showed CUDA Toolkit 12.8 and two RTX 4090
cards. The first run deliberately uses only GPU 0; the two 24 GB devices are
separate devices, not one pooled 48 GB GPU.

## Install one Conda environment

```bash
unzip tsfm_oos_research.zip
cd tsfm_oos_research

bash scripts/setup_env.sh

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tsfm
bash scripts/check_env.sh
```

The setup script creates one environment named `tsfm`, installs the CUDA 12.8
PyTorch wheel, and installs this repository plus its model adapters. It uses
`--no-cache-dir` to avoid growing the server's existing pip cache.

## Reuse the existing Hugging Face cache

The launchers default to:

```bash
HF_HOME="$HOME/.cache/huggingface"
HF_HUB_CACHE="$HF_HOME/hub"
HF_DATASETS_CACHE="$HF_HOME/datasets"
```

This reuses the existing Hugging Face cache. Dataset files and model weights are
not copied into the repository. Set `HF_HOME` before running if the cache is at a
different path.

## Run a smoke test first

```bash
bash scripts/run_smoke.sh
```

The smoke test uses one window and at most two target series per task. It validates
data loading, model imports, checkpoint loading, prediction output shapes and
metric serialization. Smoke-test scores are not paper results.

## Run the pilot baselines

Only after the smoke test passes:

```bash
bash scripts/run_baselines.sh
```

The default run evaluates all configured target series over five windows for all
five baselines, sequentially on GPU 0.

To use GPU 1 instead:

```bash
GPU=1 bash scripts/run_baselines.sh
```

To run only selected models:

```bash
MODELS=last_value,seasonal_naive,tirex2 bash scripts/run_baselines.sh
```

## Outputs

Each run creates:

```text
outputs/<run-name>/
├── metrics.csv
├── summary.csv
├── predictions.parquet
├── run_manifest.json
└── errors.jsonl
```

`metrics.csv` contains one row per model/task/window/target series.
`summary.csv` contains means and standard deviations across series/windows.
`predictions.parquet` contains point and 10/50/90% quantile forecasts.
`run_manifest.json` records package versions and run settings.
`errors.jsonl` records model-level failures; failed models are not silently scored.

## Methodological boundary

This baseline bundle evaluates **clean chronological forecasting**. It does not yet
simulate out-of-order arrival, late-event correction, watermarking, checkpoint replay,
or the proposed state-repair method. Those experiments belong in later experiment
stages and must not be inferred from these clean-order results.

## Upstream references

- FEV evaluation framework: https://github.com/autogluon/fev
- FEV task catalogue: https://github.com/autogluon/fev/tree/main/benchmarks/fev_bench
- TiRex-2: https://github.com/NX-AI/tirex-2
- TimesFM: https://github.com/google-research/timesfm
- Chronos: https://github.com/amazon-science/chronos-forecasting

Before publishing the repository, select the project license and verify the
licenses/model cards of each checkpoint and dataset.
