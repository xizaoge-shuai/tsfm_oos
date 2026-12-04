# Chronological Foundation Model Baselines

Date: 2026-12-04

## Models

- TiRex-2
- TimesFM 3.0
- Chronos-2

## Datasets

- ETT_15T
- epf_np
- hospital_admissions_1W

## Evaluation protocol

- Zero-shot forecasting
- Chronological observations
- Context length: 2048
- Five evaluation windows per task
- All available target series
- Target-only forecasting
- Univariate-per-channel evaluation
- No future covariates

## Results

Each model directory contains:

- metrics.csv: per-series/window metrics
- summary.csv: mean and standard deviation
- predictions.parquet: raw forecasts and ground truth
- run_manifest.json: experiment configuration and environment
- errors.jsonl: execution errors
- run.log: original execution log

comparison_summary.csv combines all three models.

## Scope and limitations

This is a preliminary chronological forecasting pilot,
not the final full-scale benchmark.

It does not evaluate out-of-sequence event recovery,
late-event correction, checkpoint recovery or the proposed method.

Only five windows per dataset were evaluated.

## Reproducibility

environment.txt records the server environment.

provenance/local_source_changes.patch preserves tracked
local source changes relative to the recorded Git baseline.

Model weights and downloaded datasets are not included.
