# Pipeline overview

MetaTextile-MechAnalyzer uses a **two-phase pipeline** designed to separate:

- **Phase 1 (curation)**: plotting for QA + interactive ROI selection + generation of configuration artifacts
- **Phase 2 (analysis)**: quantitative metrics extraction + plots + optional exports + optional report

Phase-specific details live here:

- Phase 1: [docs/pipeline/README-phase-1-plotting.md](docs/pipeline/README-phase-1-plotting.md)
- Phase 2: [docs/pipeline/README-phase-2-analysis.md](docs/pipeline/README-phase-2-analysis.md)

## “Databases” and responsibilities

- `configs/` is the **versioned configuration database** (committed).
  - `configs/<case>/...` defines a specific analysis case.
  - `configs/material_properties.json` provides material constants used by some analyses.
- `data/` is the **local data database** (datasets + generated outputs; usually not committed).
  - `data/<case>/output/csvs/<TestType>/...` stores the raw/treated CSVs.

## Typical workflow

1. Prepare the dataset under `data/<case>/output/csvs/<TestType>/...`.
2. Configure the case in `configs/<case>/plot_config.json` (set `data_folder`).
3. Run Phase 1:

   ```bash
   python scripts/run_plotting.py --config configs/<case>/plot_config.json
   ```

4. Complete any required manual fields in `configs/<case>/sample_metadata.json` (notably `equivalent_area`).
5. Run Phase 2 (choose relevant analysis flags):

   ```bash
   python scripts/run_analysis.py --config configs/<case> --help
   python scripts/run_analysis.py --config configs/<case> --stiffness
   ```

6. Optional report:

   ```bash
   python scripts/create_report.py --config configs/<case> --output report.pdf
   ```

## Outputs (where to look)

- Phase 1 outputs: `data/<case>/output/results_analysis_1/`
- Phase 2 outputs: `data/<case>/output/results_analysis_2/`
