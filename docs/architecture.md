# Repository architecture

The repository follows a research-code layout inspired by two complementary
public projects:

- MMDM keeps a small benchmark/evaluation package, examples, docs, tests and
  configuration in clearly separated top-level directories.
- Skill-Alpha uses a `src/` package layout, separates training launchers from
  inference/evaluation code, documents external model/data mounts, and ignores
  generated outputs.

This project uses the second pattern for the installable Python package and the
first pattern for baseline/evaluation tooling.

## Directory responsibilities

- `src/tsfm_oos/`: shared data ingestion, evaluation metrics, runner and runtime
  utilities. This is the installable project package.
- `baselines/`: baseline-specific adapters. Third-party model source trees and
  weights are not vendored here.
- `data/`: local data mount points and documentation. Dataset files are fetched
  from the official FEV Hugging Face repository into the Hugging Face cache.
- `configs/`: task definitions and experiment settings.
- `experiments/`: experiment-level protocol notes and future RQ-specific launchers.
- `scripts/`: environment setup, preflight checks and reproducible launch commands.
- `outputs/`, `logs/`, `reports/`: generated artifacts; ignored by Git.
- `src/tsfm_oos/methods/`: reserved for the proposed method. This baseline bundle
  intentionally contains no method implementation.

## Why there is no `third_party/verl/`

Skill-Alpha includes a project-owned `verl/` checkout because its training stack
depends on a modified, locally maintained framework copy. This project currently
uses public pip/model APIs and does not have a project-owned fork to vendor.
Adding an entire upstream repository would unnecessarily bloat the project and
create a maintenance/licensing burden.
