# Phase 2 — Mechanical analysis + exports

Phase 2 runs the mechanical analysis routines and produces derived metrics, plots, and optional exports.

This phase assumes Phase 1 has already created the case artifacts (ROI + metadata) and that the dataset is organized under `data/<case>/output/csvs/`.

## Entry point

```bash
python scripts/run_analysis.py --config configs/<case>
```

## Workflow Overview

Phase 2 is designed to run either as a **full analysis** or as **targeted routines** while you iterate.

- If you run **with no analysis flags**, the script runs all supported analyses.
- If you pass one or more flags (e.g., `--stiffness`, `--energy-absorption`), it runs only the selected routines.

### Basic Commands Helper

```bash
# Help / discover all flags
python scripts/run_analysis.py --help

# Run everything (default behavior when no analysis flags are provided)
python scripts/run_analysis.py --config configs/<case>

# Run analysis families
python scripts/run_analysis.py --config configs/<case> --stiffness
python scripts/run_analysis.py --config configs/<case> --energy
python scripts/run_analysis.py --config configs/<case> --friction
python scripts/run_analysis.py --config configs/<case> --impact

# Narrow the run
python scripts/run_analysis.py --config configs/<case> --test-types Breakage
python scripts/run_analysis.py --config configs/<case> --sample-types AW6-3x3_100

# Faster / CI-like runs
python scripts/run_analysis.py --config configs/<case> --no-plots

# Exports
python scripts/run_analysis.py --config configs/<case> --export-excel
python scripts/run_analysis.py --config configs/<case> --export-json
```

## Inputs

- Required configs under `configs/<case>/`:
  - `analysis_config.json`
  - `sample_metadata.json`
  - `roi_config.json` (required for ROI-dependent metrics such as $E_\mathrm{init}$)
- Dataset under `data/<case>/output/csvs/<TestType>/...`

In `analysis_config.json`, `data_folder` typically points to:

- `data/<case>/output/csvs`

Some routines also depend on the material property database:

- `configs/material_properties.json`

## Rationale (what Phase 2 is trying to quantify)

Phase 2 is organized into mechanical “families” that match typical questions about textile metamaterials:

- **Stiffness**: how stiffness evolves across deformation regimes (yield/plateau/densification style behavior), and which strain windows are “safe” to operate in.
- **Energy absorption**: how much energy is absorbed/dissipated over the stress–strain response, including normalized measures such as SEA.
- **Multicycle behavior**: how dissipation, recovery, and stiffness evolve over repeated cycles (conditioning / degradation).
- **Friction/dissipation proxies**: derived indicators that combine geometric/contact assumptions with measured dissipation (often requiring outputs from other analyses).
- **Impact (impulsive response)**: energy dissipation, force/efficiency, and kinematic/rebound metrics extracted from Impact tests.

For the definitive list of extracted fields and naming, use: [docs/pipeline/README-metrics.md](docs/pipeline/README-metrics.md)

## Outputs

- Results written under `data/<case>/output/results_analysis_2/` (default).
- Some workflows update `configs/<case>/sample_metadata.json` with derived metrics.

If enabled, Phase 2 can also export results:

- `--export-excel`
- `--export-json`

## Result folder structure (after a full run)

The exact files produced depend on the analyses enabled and the dataset, but a full run typically produces a structure like:

```
data/<case>/output/results_analysis_2/
  stiffness/
    initial_modulus/
      results.json
      plots/
      diagnostic_plots/
    modulus_variation/
      results.json
      plots/
      diagnostic_plots/
    ashby/
      results.json
      plots/
      diagnostic_plots/
    load_bearing/
      results.json
      plots/
      diagnostic_plots/
  energy_and_recovery/
    absorption_analysis/
      results.json
      plots/
      diagnostic_plots/
    multicycle_analysis/
      results.json
      plots/
      diagnostic_plots/
  friction/
    friction_analysis/
      results.json
      plots/
      diagnostic_plots/
  impact/
    energy/
      results.json
      plots/
      diagnostic_plots/
    force_and_efficiency/
      results.json
      plots/
      diagnostic_plots/
    kinematic/
      results.json
      plots/
      diagnostic_plots/
```

This matches the example output layout under `data/example/output/results_analysis_2/`.

## Selecting analyses

Phase 2 is organized into analysis groups and/or specific routines. To discover available options:

```bash
python scripts/run_analysis.py --help
```

Typical usage enables one or more groups:

```bash
python scripts/run_analysis.py --config configs/<case> --stiffness
python scripts/run_analysis.py --config configs/<case> --energy
python scripts/run_analysis.py --config configs/<case> --friction
python scripts/run_analysis.py --config configs/<case> --impact

Impact targeted runs:

```bash
python scripts/run_analysis.py --config configs/<case> --impact-energy
python scripts/run_analysis.py --config configs/<case> --impact-force-and-efficiency
python scripts/run_analysis.py --config configs/<case> --impact-kinematic
```
```

Common “targeted” runs (useful during development/debugging):

```bash
# Initial elastic modulus (requires ROI + equivalent_area)
python scripts/run_analysis.py --config configs/<case> --initial-modulus

# Tangent modulus evolution and related features
python scripts/run_analysis.py --config configs/<case> --variation-modulus-analysis

# Ashby-style charts
python scripts/run_analysis.py --config configs/<case> --ashby

# Load-bearing analysis
python scripts/run_analysis.py --config configs/<case> --load-bearing

# Energy absorption only
python scripts/run_analysis.py --config configs/<case> --energy-absorption

# Multicycle only
python scripts/run_analysis.py --config configs/<case> --multicycle
```

### Dependency note (friction)

Friction-style analyses commonly depend on results/structures produced by stiffness and multicycle routines. If you see missing-field errors when running `--friction` alone, run a broader set first:

```bash
python scripts/run_analysis.py --config configs/<case> --stiffness --multicycle --friction
```

## Metrics extracted (deep report)

Phase 2 writes results in two complementary ways:

1. **Per-analysis `results.json` files** under `data/<case>/output/results_analysis_2/<category>/<analysis>/results.json`.
2. **Consolidated metadata** written into `configs/<case>/sample_metadata.json` under the `samples` map, keyed by sample type.

This section documents the **metric names and storage keys** used by the current code.

### Stiffness metrics

**Stored under**: `samples.<sample_type>.modulus_features` (tangent modulus feature dictionary)

Common keys (each typically has a corresponding `_std` field when averaging multiple tests):

- Yield: `yield_strain`, `yield_stress`, `yield_modulus`
- Plateau: `plateau_start_strain`, `plateau_end_strain`, `plateau_modulus`
- Densification: `densification_calc_strain`, `densification_modulus`
- Jamming/max: `jamming_strain`, `max_strain`

Additional top-level stiffness-derived properties may be present (e.g., effective modulus and safe operating range) depending on enabled routines.

### Energy & recovery metrics (Breakage/Cycle)

**Stored under**: `samples.<sample_type>.energy_and_recovery_features`

Energy metrics are stored as **arrays evaluated at standardized points**. For each metric family (e.g., `SEA_full`, `SEA_sampled`, `energy_density_full`, `efficiency_full`, ...), three arrays are typically written per evaluation method:

- Percent-interval arrays (5 points: 20%, 40%, 60%, 80%, 100% of max strain)
  - `strain_<metric>_percent`
  - `<metric>_percent`
  - `<metric>_percent_std`
- Key-point arrays (3 points: yield, jamming, total)
  - `strain_<metric>_key`
  - `<metric>_key`
  - `<metric>_key_std`

Where `<metric>` is one of:

- `SEA_full`, `SEA_sampled`
- `energy_density_full`, `energy_density_sampled`
- `efficiency_full`, `efficiency_sampled`

### Multicycle metrics (MultiCycles)

**Stored under**: `samples.<sample_type>.multicycle_analysis_results`

All metrics are stored as arrays where each element corresponds to a cycle (with optional `_std` arrays when averaging):

- `cycle_counts`
- `SEA_dissipation_per_cycle`
- `ED_dissipation_per_cycle`
- `sdc_per_cycle`
- `secant_modulus_per_cycle`
- `recovery_ratio_per_cycle`
- `recovery_ratio_deformation_per_cycle`
- `deformation_ratio_per_cycle`

### Friction / dissipation proxy metrics

**Stored under**: `samples.<sample_type>.friction_analysis_results`

Current friction analysis saves a per-sample-type dictionary including both derived friction terms and referenced upstream values:

- Geometry/contact: `cs`, `cs_density`, `total_unit_cells`
- Friction synergy / locking: `psi_firstCycle`, `psi_lastCycle`, `lambda_value`
- Referenced stiffness terms: `stiffness_contrast_ratio`, `cooperative_gain_factor`, `yield_stress`, `plateau_modulus`
- Referenced multicycle terms: `SEA_dissipation_firstCycle`, `SEA_dissipation_lastCycle`, `ED_dissipation_firstCycle`, `ED_dissipation_lastCycle`, `sdc_firstCycle`, `sdc_lastCycle`

### Full tables

For an expanded, table-oriented report (units, descriptions, and examples), see: [docs/pipeline/README-metrics.md](docs/pipeline/README-metrics.md)

### Impact metrics (Impact)

Impact Phase 2 writes results and updates consolidated sample metadata under three separate keys:

- `samples.<sample_type>.impact-energy`
- `samples.<sample_type>.impact-force`
- `samples.<sample_type>.impact-kinematics`

Several Impact metrics optionally use instrument channels when present in the CSV:

- `Calculated energy (J)`
- `Calculated velocity (m/s)`
- `Calculated impulse (Ns)`

## Optional report generation

```bash
python scripts/create_report.py --config configs/<case> --output report.pdf
```

Report generation generally requires a LaTeX installation (e.g., `pdflatex`).

## Troubleshooting

- **Empty outputs**: verify `data_folder` and the `csvs/<TestType>/...` layout.
- **ROI-dependent errors**: ensure `configs/<case>/roi_config.json` exists and is consistent.
- **Geometry/material lookup errors**: verify keys and required fields in `sample_metadata.json` and `configs/material_properties.json`.

## Tips

- Use `--test-types` and `--sample-types` to narrow runs while iterating.
- Use `--no-plots` for faster headless execution (e.g., CI-like runs).
