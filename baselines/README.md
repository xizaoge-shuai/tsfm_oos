# Baseline adapters

This directory contains the project's baseline adapters, separated by model
family.

```text
baselines/
├── classical/
│   ├── last_value.py
│   └── seasonal_naive.py
├── foundation_models/
│   ├── tirex2.py
│   ├── timesfm3.py
│   └── chronos2.py
├── common.py
└── registry.py
```

These files are integration wrappers around public upstream APIs. They are not
copies of the TiRex-2, TimesFM or Chronos source repositories. Model weights are
downloaded/cached separately by the upstream libraries.
