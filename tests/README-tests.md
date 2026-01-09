# Tests: README

This repository includes a small but intentionally structured test suite.
The goal is to keep day-to-day development fast (smoke tests) while still having a realistic end-to-end check (integration test) that runs the full pipeline on the shipped `example` case.

## TL;DR (common commands)

Install dev dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run the default test suite (fast; excludes integration):

```bash
pytest -q
```

Run integration tests (slower; runs the pipeline end-to-end):

```bash
pytest -q -m integration
```

Run a single file:

```bash
pytest -q tests/test_runtime_coverage.py
```

Run a single test by name:

```bash
pytest -q -k "example_case"
```

## What tests exist (and why)

### 1) Smoke / runtime coverage tests (fast)

File: `tests/test_runtime_coverage.py`

These tests are designed to catch issues that often break repos during refactors:

- import errors (missing dependencies, wrong package paths)
- CLI wiring regressions (argparse changes)
- accidental re-introduction of legacy import paths

They **do not** require any datasets and **do not** execute heavy computations.

What’s inside:

- `test_run_analysis_argparse_smoke`
  - Imports `scripts/run_analysis.py` and validates argparse wiring.
- `test_run_plotting_argparse_smoke`
  - Imports `scripts/run_plotting.py` and exercises its CLI flag preprocessing.
  - It monkeypatches out the plotting routine so no matplotlib heavy work runs.
- `test_heavy_module_imports_smoke`
  - Imports the “heavier” analysis/plotting modules to ensure dependencies exist.

### 2) Example-case integration test (real pipeline; slower)

File: `tests/test_example_case_integration.py`

This test runs:

- Phase 1: `scripts/run_plotting.py` (non-interactive) with `--skip-roi --no-auto-generate`
- Phase 2: `scripts/run_analysis.py` (full analysis suite)

…and asserts that key `results.json` outputs were generated.

Why it exists:

- It protects against “it imports but doesn’t run” regressions.
- It catches config-schema drift.
- It exercises real data loading, plotting, and output writing.

### 3) Test environment configuration

File: `tests/conftest.py`

This file sets up a few defaults so tests are reliable in CI and for local dev:

- Adds the repo root and `src/` to `sys.path`
  - This lets subprocesses and direct imports work without requiring installation.
- Sets `MPLBACKEND=Agg`
  - This forces headless matplotlib (no GUI needed).

## Unit vs Integration: how selection works

This project uses a pytest marker to distinguish fast tests from slow, data-dependent tests.

- `integration` marker: end-to-end run on the shipped example dataset.
- Default pytest behavior: **integration tests are skipped by default**.

This is configured in `pyproject.toml`:

- `markers = ["integration: ..."]`
- `addopts = "-m 'not integration'"`

So:

- `pytest` runs **only fast tests**.
- `pytest -m integration` runs **only integration tests**.

If you want to run everything (fast + integration) explicitly:

```bash
pytest -q -m "not integration or integration"
```

(That expression is verbose, but it makes the intent explicit.)

## Data and outputs: important behavior

### The repo ships an `example` case

Integration testing relies on:

- Configs:
  - `configs/example/plot_config.json`
  - `configs/example/analysis_config.json`
  - `configs/example/roi_config.json`
  - `configs/example/sample_metadata.json`
- Data:
  - `data/example/output/csvs/<TestType>/*.csv`

### Integration test does NOT mutate tracked outputs

The integration test is intentionally **non-mutating**:

- It copies `configs/example/*.json` into a pytest temporary folder.
- It points `plot_config.json` to a temporary output folder.
- It points `analysis_config.json` to:
  - read CSVs from a temporary path (symlinked or copied)
  - write `results_analysis_1/` and `results_analysis_2/` under that temp folder
  - update a temporary copy of `sample_metadata.json`

This means:

- Running `pytest -m integration` should not dirty your git working tree.
- You can run it repeatedly without “old outputs” causing false positives.

## Common issues & troubleshooting

### 1) Matplotlib tries to open a window / fails in headless mode

Symptoms:

- errors about display/GUI toolkits
- tests hanging when plots are generated

Fix:

- Ensure `MPLBACKEND=Agg` is set (tests do this automatically).
- If you run scripts manually, you can do:

```bash
MPLBACKEND=Agg python scripts/run_analysis.py --config configs/example
```

### 2) Import errors when running scripts via subprocess

The integration test runs pipeline scripts in subprocesses.
It injects `PYTHONPATH=src` so that imports resolve without requiring `pip install -e .`.

If you run scripts manually and see import errors, either:

- run `python -m pip install -e .` (recommended), or
- run with `PYTHONPATH=src`.

### 3) Integration test is slow

It is expected to be slower, because it runs the real pipeline and generates plots.

Tips:

- Run `pytest -q` during development and use integration only before merging/releasing.
- If you’re changing only documentation, avoid integration runs.

### 4) Missing example dataset/configs

If someone checks out the repo without the example dataset/configs, the integration test will:

- detect missing files and `pytest.skip(...)`

So CI should include the example case if you expect integration tests to run there.

## How to add new tests (recommended patterns)

### Prefer fast tests by default

Add new tests to the default suite when possible:

- pure functions
- file-path logic
- config schema validation
- “imports work” smoke checks

### Use `integration` marker only for end-to-end runs

If you add a new test that:

- reads real CSVs
- writes many plots/files
- runs for more than a few seconds

…mark it with `@pytest.mark.integration`.

### Keep integration tests non-mutating

Follow the existing pattern in `tests/test_example_case_integration.py`:

- use `tmp_path`
- copy configs to a temp dir
- redirect outputs to a temp dir
- (optionally) symlink the CSV folder to keep it fast

## Notes for CI

A typical CI approach is:

- Always run: `pytest -q`
- Optionally (nightly / manual / release): `pytest -q -m integration`

This keeps PR feedback fast while still having an end-to-end safety net.
