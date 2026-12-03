# Baseline protocol

## Included methods

1. Last Value: repeats the last observed target value across the forecast horizon.
2. Seasonal Naive: repeats the last observed seasonal cycle.
3. TiRex-2: zero-shot inference through the official `tirex2` package.
4. TimesFM 3.0: zero-shot inference through the official `TimesFM3Evaluator`.
5. Chronos-2: zero-shot inference through the official `Chronos2Pipeline`.

## Common settings

- One GPU per run; default visible device is GPU 0.
- Maximum context length: 2,048.
- Five evaluation windows per task.
- Target-only, univariate-per-channel evaluation.
- No fine-tuning.
- Model adapters run sequentially to reduce VRAM contention.
- Seed 42 is recorded for reproducibility; deterministic model inference depends
  on the upstream model implementation.

## Metrics

Point metrics:
- MAE
- RMSE
- MASE
- sMAPE
- WAPE

Probabilistic metrics for models returning quantiles:
- pinball loss at q10, q50 and q90;
- mean pinball loss across these three quantiles;
- an explicitly project-defined normalized `wql_10_50_90` summary;
- empirical 80% interval coverage and interval width.

Classical point baselines use degenerate quantiles (`q10=q50=q90=point forecast`).
Their interval metrics should therefore be interpreted as point-baseline diagnostics,
not calibrated uncertainty estimates.

The project-defined `wql_10_50_90` is not claimed to be the official FEV WQL metric.
