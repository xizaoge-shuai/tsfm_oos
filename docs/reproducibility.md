# Reproducibility and artifact policy

## Environment

- Conda environment: `tsfm`
- Python: 3.11
- PyTorch: 2.8.0 CUDA 12.8 wheel
- CUDA Toolkit on the host: not modified by the setup script
- Hugging Face cache: `$HOME/.cache/huggingface` by default

## Run identity

Every run writes `run_manifest.json`, including:
- timestamp and host platform;
- Python and package versions;
- selected models and model identifiers;
- task config path;
- context length, number of windows, batch size and device;
- Hugging Face cache location;
- completed models and per-model loading/inference information.

## Git policy

Commit source code, configs, documentation, tests and small figures.
Do not commit:
- model weights/checkpoints;
- raw or processed datasets;
- prediction dumps and run logs;
- cache directories;
- API keys or `.env`.

Large outputs should be kept on the experiment server or in an explicitly
configured artifact store. The Git repository should remain a code/reproduction
repository, not a model/data archive.
