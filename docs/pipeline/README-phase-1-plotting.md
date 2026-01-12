# Phase 1 — Plotting + ROI selection (curation)

Phase 1 is the **curation** stage of the pipeline. It focuses on producing trustworthy plots for QA and collecting the minimal manual inputs that Phase 2 needs to compute metrics robustly.

## Rationale (why this phase exists)

Textile / architected-material test datasets typically need **multiple interdependent configs** to be consistent (groupings, palettes, metadata, ROI selection, and analysis settings). Creating and maintaining these by hand is error-prone.

Phase 1 implements a **progressive refinement workflow**:

- **Visual-first**: always plot curves before extracting metrics.
- **Interactive refinement**: ROI boundaries for $E_\mathrm{init}$ often require expert judgment.
- **Automated configuration**: generate the Phase 2 artifacts in the correct format.
- **Restartable phases**: allow reruns (plot-only, ROI-only, etc.) without redoing everything.

Phase 1 intentionally does **not** do statistical summaries; those are handled in Phase 2.

## Entry point

```bash
python scripts/run_plotting.py --config configs/<case>/plot_config.json
```

## Workflow Overview

Phase 1 is designed to be restartable and to progressively refine the case configuration:

- **Phase 1A — Curve plotting**: generate plots for Breakage/Cycle/MultiCycles/Impact to validate signal quality and grouping.
- **Phase 1B — Sample metadata scaffold**: auto-generate `sample_metadata.json` from naming conventions and flag missing critical fields.
- **Phase 1C — ROI selection + $E_\mathrm{init}$ feedback**: interactively define strain ROI(s) and compute $E_\mathrm{init}$ in real time.
- **Phase 1D — Analysis config generation**: write an `analysis_config.json` consistent with the dataset layout and metadata.

### Basic Commands Helper

```bash
# Help
python scripts/run_plotting.py --help

# Create a default case config scaffold (writes under configs/<case>/)
python scripts/run_plotting.py --save-default-config
python scripts/run_plotting.py --save-default-config case-1

# List available palettes
python scripts/run_plotting.py --list-palettes

# Run Phase 1 (config argument can be a case folder name or a path)
python scripts/run_plotting.py --config case-1
python scripts/run_plotting.py --config configs/case-1/plot_config.json

# Skip ROI step (reuse an existing roi_config.json)
python scripts/run_plotting.py --config case-1 --skip-roi

# Choose ROI mode
python scripts/run_plotting.py --config case-1 --roi-mode per_type
python scripts/run_plotting.py --config case-1 --roi-mode per_sample

# Choose E_init method
python scripts/run_plotting.py --config case-1 --e-init-method endpoints
python scripts/run_plotting.py --config case-1 --e-init-method regression

# Plot-only run (do not write/update configs)
python scripts/run_plotting.py --config case-1 --no-auto-generate
```

## Inputs

- `configs/<case>/plot_config.json`
  - Must include `data_folder` (typically `data/<case>/output`).

## Expected data layout

Phase 1 reads CSVs from the case `data_folder`:

- `data_folder/csvs/Breakage/*.csv`
- `data_folder/csvs/Cycle/*.csv`
- `data_folder/csvs/MultiCycles/*.csv`
- `data_folder/csvs/Impact/*.csv`

Impact note:

- Some Impact CSVs are raw instrument exports that contain an extra “units row” and other formatting quirks.
- Phase 1 will auto-detect those files, clean them into the pipeline’s canonical format, and create a one-time backup copy under `data_folder/csvs/Impact-raw/`.

## Outputs

### Plots

- Written under `data_folder/results_analysis_1/`.

For Impact, plots are saved under `data_folder/results_analysis_1/impact/` and curves are ordered by impact energy (from lowest to highest) when that energy token is present in the filename (see the naming guide).

### Configuration artifacts

Phase 1 produces/updates files under `configs/<case>/` that Phase 2 will consume:

- `sample_metadata.json`
- `roi_config.json`
- `analysis_config.json`

## What Phase 1 is doing (conceptually)

- **Plotting for QA**: quickly validate raw curves, groupings, and normalization.
- **Interactive ROI selection**: pick the strain window used for $E_\mathrm{init}$ extraction.
- **Metadata generation**: create a per-type metadata scaffold that you complete/confirm.

## Common flags

- `--skip-roi` to reuse an existing ROI config
- `--roi-mode per_type|per_sample`
- `--e-init-method endpoints|regression`
- `--no-auto-generate` to prevent writing/updating case config artifacts

## Manual step: `equivalent_area`

ROI-based $E_\mathrm{init}$ calculation requires `equivalent_area` per sample type. If missing, edit:

- `configs/<case>/sample_metadata.json`

Then re-run Phase 1 (or at least the ROI step) so downstream analyses have the required inputs.

## ROI modes and $E_\mathrm{init}$ methods

### ROI modes

- `per_type`: one ROI for each sample type (faster; good when samples are consistent).
- `per_sample`: ROI per file/sample (slower; useful when tests vary significantly).

### $E_\mathrm{init}$ extraction

- `endpoints` (default): uses only first/last points inside the ROI.
  - More robust to noise typical of textile tests.
  - Recommended when curves are noisy or have micro-slips.
- `regression`: uses all points in the ROI with a linear fit.
  - More sensitive to noise.
  - Useful when the ROI is very clean and you want to use all points.

## Troubleshooting

- **Interactive window does not open**: you are likely running headless/no-GUI. Run locally with GUI support.
- **No CSVs found**: confirm `data_folder` and the `csvs/<TestType>/` subfolders exist.
- **$E_\mathrm{init}$ unstable**: adjust ROI bounds and verify `equivalent_area` values.
