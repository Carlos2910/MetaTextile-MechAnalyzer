\# MetaTextile-MechAnalyzer: Textile Mechanical Testing Analysis Tool

MetaTextile-MechAnalyzer is a Python pipeline to **plot**, **curate**, and **analyze** mechanical test datasets for textile / architected materials (e.g., braided, woven, lattice-like structures). It standardizes a two-phase workflow:

- **Phase 1**: plotting for QA + interactive ROI selection + case config generation
- **Phase 2**: mechanical analyses + exports + optional report generation

Phase 1 currently supports Breakage, Cycle, MultiCycles, and Impact datasets.

## Quick start

Phase 1 (plots + ROI + config artifacts):

```bash
python scripts/run_plotting.py --config configs/case-1/plot_config.json
```

Phase 2 (mechanical analyses):

```bash
python scripts/run_analysis.py --config configs/case-1
```

Impact-only (Phase 2):

```bash
python scripts/run_analysis.py --config configs/case-1 --impact
```

Optional report:

```bash
python scripts/create_report.py --config configs/case-1 --output report.pdf
```

## Install

This repo uses a `src/` layout and a `pyproject.toml`.

```bash
python -m pip install -e ".[dev]"
```

Alternative (requirements files):

```bash
python -m pip install -r requirements-dev.txt
```

## Repository layout (high level)

- `src/metatextile_mechanalyzer/`: installable package (core + plotting + analysis)
- `scripts/`: command-line entrypoints for Phase 1/2 and reporting
- `configs/`: versioned configuration “database” (tracked in git)
- `data/`: local data “database” (typically not committed; see `data/README-data.md`)
- `docs/`: documentation

## Documentation index

| Topic | File |
|---|---|
| Repo structure (what goes where) | [docs/README-repo-structure.md](docs/README-repo-structure.md) |
| Configs database (required JSONs + lifecycle) | [configs/README-configs.md](configs/README-configs.md) |
| Data database (expected folders + what is generated) | [data/README-data.md](data/README-data.md) |
| Tests (what runs in CI + how to run locally) | [tests/README-tests.md](tests/README-tests.md) |
| Pipeline overview (Phase 1 → Phase 2) | [docs/pipeline/README-pipeline-overview.md](docs/pipeline/README-pipeline-overview.md) |
| Phase 1 — Plotting + ROI selection | [docs/pipeline/README-phase-1-plotting.md](docs/pipeline/README-phase-1-plotting.md) |
| Phase 2 — Mechanical analysis | [docs/pipeline/README-phase-2-analysis.md](docs/pipeline/README-phase-2-analysis.md) |
| Metrics reference (extracted features) | [docs/pipeline/README-metrics.md](docs/pipeline/README-metrics.md) |
| Sample naming convention | [docs/pipeline/README-sample-naming.md](docs/pipeline/README-sample-naming.md) |
| Palette database (colors + usage) | [docs/pipeline/README-palette-database.md](docs/pipeline/README-palette-database.md) |
| Phase 0 — Pre-data treatment (notebook workflow) | [docs/README-phase-0-pre-data-treatment.md](docs/README-phase-0-pre-data-treatment.md) |

## Configuration (what files matter)

- `configs/material_properties.json`: material “database” (solid density/modulus, etc.)
- `configs/<case>/plot_config.json`: Phase 1 plotting + case definition (must include `data_folder`)
- `configs/<case>/sample_metadata.json`: auto-generated + manually completed sample metadata
- `configs/<case>/roi_config.json`: ROI selections for E_init extraction
- `configs/<case>/analysis_config.json`: Phase 2 config (data paths, mappings, output folder, exports)

Outputs are written under the case data folder:

- Phase 1: `data/<case>/output/results_analysis_1/`
- Phase 2: `data/<case>/output/results_analysis_2/`

## Technical details

- **Python package**: code lives in `src/metatextile_mechanalyzer/` (no legacy import paths).
- **Entrypoints**:
  - Phase 1: `python scripts/run_plotting.py --config <case|path>`
  - Phase 2: `python scripts/run_analysis.py --config <case|path>`
  - Report: `python scripts/create_report.py --config <case|path>`
- **Headless plotting**: tests/CI run matplotlib with `MPLBACKEND=Agg`.
- **Interactive ROI**: Phase 1 ROI selection uses matplotlib interaction and requires a GUI-capable environment.
- **Exports**: Phase 2 can export results to Excel/JSON depending on config/flags.

## Impact (Phase 2)

Phase 2 includes three Impact analysis routines:

- **Energy dissipation**: absorbed/recovered/dissipated energy segmentation from Force–Displacement, plus instrument comparisons.
- **Force & efficiency**: peak/average force and efficiency indicators (e.g., DLE, densification ratio).
- **Kinematics & rebound**: displacement/velocity/rebound/restition metrics using instrument channels.

Typical usage:

```bash
python scripts/run_analysis.py --config configs/<case> --impact
# or run a specific impact routine
python scripts/run_analysis.py --config configs/<case> --impact-energy
python scripts/run_analysis.py --config configs/<case> --impact-force-and-efficiency
python scripts/run_analysis.py --config configs/<case> --impact-kinematic
```

## Limitations

- This repository does **not** ship full experimental datasets; you must place your CSVs under `data/<case>/output/csvs/<TestType>/...`. (A small `data/example/` case is included for documentation and integration testing.)
- Some Impact CSVs may be raw instrument exports; Phase 1 can standardize these files and will save originals under `csvs/Impact-raw/`.
- ROI-based E_init workflows require `equivalent_area` for each sample type (a manual measurement step).
- Report generation requires a LaTeX installation (`pdflatex`) and may not work out-of-the-box on all systems.
- Several routines assume consistent sample naming + CSV column naming (see the naming and configs docs).

## Citation

If you use this pipeline in academic work, please cite it.

**BibTeX**

```bibtex
@software{metatextile_mechanalyzer,
  title        = {MetaTextile-MechAnalyzer: Textile Mechanical Testing Analysis Tool},
  author       = {Carlos Aguilar Vega},
  year         = {2026},
  url          = {https://github.com/Carlos2910/MetaTextile-MechAnalyzer.git},
  version      = {0.1.0}
}
```

**APA**

Aguilar Vega, C. (2026). *MetaTextile-MechAnalyzer: Textile Mechanical Testing Analysis Tool* (Version 0.1.0) [Software]. https://github.com/Carlos2910/MetaTextile-MechAnalyzer.git

**Plain text**

Carlos Aguilar Vega (2026). MetaTextile-MechAnalyzer: Textile Mechanical Testing Analysis Tool (v0.1.0). Retrieved from https://github.com/Carlos2910/MetaTextile-MechAnalyzer.git

## Contributing

Contributions are welcome.

- Open an issue describing the bug/feature (include a minimal reproduction when possible).
- Prefer small, reviewable PRs.
- Add or update tests when changing behavior.

Development checks:

```bash
pytest -q
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) file for details.

MetaTextile-MechAnalyzer - Advancing textile characterization through automated mechanical analysis.
