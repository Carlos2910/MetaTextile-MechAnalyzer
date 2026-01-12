# README-repo-structure

This repository is organized as a clean, installable Python project with clear separation between:
- library code (`src/`)
- runnable entrypoints (`scripts/`)
- versioned case configurations (`configs/`)
- local datasets + generated outputs (`data/`)
- documentation (`docs/`)
- notebooks (`notebooks/`)

## Top-level folders

- `src/metatextile_mechanalyzer/`: core implementation (importable package)
- `scripts/`: CLI-style scripts that run the pipeline
- `configs/`: versioned configuration database (per case/study)
- `data/`: local data database (datasets + outputs; typically ignored in git)
- `docs/`: project documentation (all docs are named `README-xxx.md`)
- `notebooks/`: Jupyter notebooks (Phase 0 and scratch)
- `tools/`: one-off helper scripts
- `tests/`: automated tests

## Key analysis modules

- `src/metatextile_mechanalyzer/analysis/impact/`: Impact Phase 2 analyses (energy, force/efficiency, kinematics) and shared per-test helpers.

For how to run tests (fast vs integration) see: [tests/README-tests.md](../tests/README-tests.md).

## Naming convention

- Only the repository root uses `README.md`.
- All other documentation files are named `README-xxx.md`.
