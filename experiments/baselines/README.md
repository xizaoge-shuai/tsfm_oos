# Clean-order baseline pilot

Run `bash scripts/run_smoke.sh` first. After all model adapters pass, run
`bash scripts/run_baselines.sh`.

The active settings are in `configs/experiments/baseline_pilot.yaml`, and the
dataset tasks are in `configs/datasets/fev_pilot.yaml`.

This experiment is the reference clean-order forecasting baseline only. It does
not implement late-arrival handling or the proposed method.
