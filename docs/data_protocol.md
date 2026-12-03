# Data protocol

## Source

The pilot tasks use `autogluon/fev_datasets`, as configured in
`configs/datasets/fev_pilot.yaml`. FEV loads the requested dataset configurations
through Hugging Face Datasets and stores them in the shared Hugging Face cache.

No dataset binaries are included in this repository.

## Evaluation windows

Each task is represented by an FEV `Task`. The loader obtains each
`EvaluationWindow` through `Task.iter_windows()`, reads the past data and
ground-truth data separately, and constructs independent univariate target
series.

The ground-truth future values are only used by the evaluator. They are never
passed to model adapters.

## Target-only comparison

The first pilot intentionally uses a common target-only protocol:

- each target channel is evaluated as an independent univariate series;
- known future covariates, static covariates and past-only covariates are not
  passed to any model;
- context is capped at 2,048 observations;
- each task uses five rolling evaluation windows.

This protocol sacrifices some native multivariate/covariate capability in order
to establish a common initial comparison. A later covariate-aware experiment
must be reported separately.

## Missing values and timestamps

Non-finite values in the historical context are linearly interpolated. A series
with no valid historical values is skipped. Future non-finite values are masked
during metric calculation.

The actual historical timestamps are retained. Chronos-2 receives these
timestamps so it can infer the sampling interval from the input series.
