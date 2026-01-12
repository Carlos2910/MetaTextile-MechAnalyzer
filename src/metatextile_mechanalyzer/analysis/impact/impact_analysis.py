"""Impact Analysis Sub-Orchestrator

Coordinates all Impact-related analyses.

This is the Phase 2 analog of Phase 1 Impact plotting/cleaning.

Metric groups are defined in: "Impact Analysis Metrics Report: PBAM A.md"
- Energy Dissipation Metrics
- Force and Structural Efficiency Metrics
- Kinematic and Rebound Metrics

Usage:
    python -m metatextile_mechanalyzer.analysis.impact.impact_analysis --config <case>

Or select a subset:
    python -m metatextile_mechanalyzer.analysis.impact.impact_analysis --config <case> --energy
"""

from __future__ import annotations

from pathlib import Path
import argparse


def run_energy_dissipation_metrics(config_path: Path, *, verbose: bool = False, no_plots: bool = False) -> dict:
    """Run Energy Dissipation Metrics for Impact tests."""
    from metatextile_mechanalyzer.analysis.impact.energy import run_energy_dissipation_analysis

    if verbose:
        print("\n" + "→" * 35)
        print("IMPACT: ENERGY DISSIPATION METRICS")
        print("→" * 35)

    return run_energy_dissipation_analysis(config_path, verbose=verbose, no_plots=no_plots)


def run_force_and_efficiency_metrics(config_path: Path, *, verbose: bool = False, no_plots: bool = False) -> dict:
    """Run Force and Structural Efficiency Metrics for Impact tests."""
    from metatextile_mechanalyzer.analysis.impact.force_and_efficiency import run_force_and_efficiency_analysis

    if verbose:
        print("\n" + "→" * 35)
        print("IMPACT: FORCE & STRUCTURAL EFFICIENCY METRICS")
        print("→" * 35)

    return run_force_and_efficiency_analysis(config_path, verbose=verbose, no_plots=no_plots)


def run_kinematic_metrics(config_path: Path, *, verbose: bool = False, no_plots: bool = False) -> dict:
    """Run Kinematic and Rebound Metrics for Impact tests."""
    from metatextile_mechanalyzer.analysis.impact.kinematic import run_kinematic_analysis

    if verbose:
        print("\n" + "→" * 35)
        print("IMPACT: KINEMATIC & REBOUND METRICS")
        print("→" * 35)

    return run_kinematic_analysis(config_path, verbose=verbose, no_plots=no_plots)


def run_all_impact_analyses(
    config_path: Path,
    *,
    analyses: list[str] | None = None,
    verbose: bool = False,
    no_plots: bool = False,
) -> dict:
    """Run selected Impact analyses.

    Parameters
    ----------
    config_path:
        Path to analysis_config.json or a config folder.
    analyses:
        List of analysis names to run. If None, run all implemented.
        Valid values: 'energy', 'force_and_efficiency', 'kinematic'
    """
    if analyses is None:
        analyses = ['energy', 'force_and_efficiency', 'kinematic']

    # ---------------------------------------------------------------------
    # Verbose: list energies found per sample type
    # ---------------------------------------------------------------------
    if verbose:
        try:
            from metatextile_mechanalyzer.analysis.utils.config_utils import GetData
            from metatextile_mechanalyzer.analysis.utils.impact_utils import group_impact_data_by_energy

            impact_data_by_sample = GetData(
                config_path if config_path.suffix == '.json' else (config_path / 'analysis_config.json'),
                'Impact',
                organize_by_sample=True,
            )
            grouped = group_impact_data_by_energy(impact_data_by_sample, strict=False)

            if grouped:
                print("\nImpact energies found (by sample type):")
                for sample_type, by_energy in grouped.items():
                    if not by_energy:
                        print(f"  - {sample_type}: (none)")
                        continue
                    energy_parts = []
                    for e, tests in by_energy.items():
                        energy_parts.append(f"{e:g}J (n={len(tests)})")
                    print(f"  - {sample_type}: " + ", ".join(energy_parts))
        except Exception as e:
            print(f"\nWarning: could not enumerate Impact energies: {e}")

    results: dict = {}

    if 'energy' in analyses:
        results['energy'] = run_energy_dissipation_metrics(config_path, verbose=verbose, no_plots=no_plots)

    if 'force_and_efficiency' in analyses:
        results['force_and_efficiency'] = run_force_and_efficiency_metrics(
            config_path, verbose=verbose, no_plots=no_plots
        )

    if 'kinematic' in analyses:
        results['kinematic'] = run_kinematic_metrics(config_path, verbose=verbose, no_plots=no_plots)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Run Impact analyses',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration folder or analysis_config.json',
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print detailed progress',
    )

    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Disable diagnostic plot generation',
    )

    # Individual analysis options
    parser.add_argument(
        '--energy',
        action='store_true',
        help='Run only Energy Dissipation Metrics',
    )

    parser.add_argument(
        '--force-and-efficiency',
        action='store_true',
        help='Run only Force and Structural Efficiency Metrics',
    )

    parser.add_argument(
        '--kinematic',
        action='store_true',
        help='Run only Kinematic and Rebound Metrics',
    )

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    analyses_to_run: list[str] = []
    if args.energy:
        analyses_to_run.append('energy')
    if args.force_and_efficiency:
        analyses_to_run.append('force_and_efficiency')
    if args.kinematic:
        analyses_to_run.append('kinematic')

    if not analyses_to_run:
        analyses_to_run = None  # run all

    print("=" * 70)
    print("IMPACT ANALYSIS SUB-ORCHESTRATOR")
    print("=" * 70)

    results = run_all_impact_analyses(
        config_path,
        analyses=analyses_to_run,
        verbose=args.verbose or True,
        no_plots=args.no_plots,
    )

    print("\n" + "=" * 70)
    print("✓ IMPACT ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nCompleted {len(results)} analysis/analyses")
