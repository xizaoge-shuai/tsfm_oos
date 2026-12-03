# Data directory

This directory contains mount points and documentation only. The current pilot
uses the public FEV dataset repository `autogluon/fev_datasets`.

FEV/Hugging Face downloads are cached under:

```text
$HF_HOME/hub
$HF_HOME/datasets
```

By default, the launch scripts reuse:

```text
$HOME/.cache/huggingface
```

Directory meanings:

- `raw/`: optional manually supplied raw files; not tracked.
- `processed/`: optional local preprocessing artifacts; not tracked.
- `splits/`: optional exported train/validation/test split manifests; small
  protocol files may be tracked, actual data files are not.

Do not copy the 97 GB existing Hugging Face cache into this repository.
