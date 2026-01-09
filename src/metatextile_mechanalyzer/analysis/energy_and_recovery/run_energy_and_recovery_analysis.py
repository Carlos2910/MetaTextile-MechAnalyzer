"""
Energy & Recovery Analysis Sub-Orchestrator

Coordinates all energy and recovery-related analyses:
- Energy absorption (SEA, volumetric energy)

Can be run standalone or called from main orchestrator.

Usage:
    # Run all energy analyses
    python -m metatextile_mechanalyzer.analysis.energy_and_recovery.run_energy_and_recovery_analysis --config case-1
    
    # Run only absorption analysis
    python -m metatextile_mechanalyzer.analysis.energy_and_recovery.run_energy_and_recovery_analysis --config case-1 --absorption
"""

from pathlib import Path
import argparse


def run_absorption_analysis(config_path: Path, verbose: bool = False):
    """Run energy absorption analysis (SEA, volumetric energy)."""
    from metatextile_mechanalyzer.analysis.energy_and_recovery.absorption_analysis import run_absorption_analysis as run_absorption
    
    if verbose:
        print("\n" + "→" * 35)
        print("ENERGY ABSORPTION ANALYSIS")
        print("→" * 35)
    
    results = run_absorption(config_path, verbose=verbose)
    return results


def run_multicycle_analysis(config_path: Path, verbose: bool = False):
    """Run multicycle behavior analysis."""
    from metatextile_mechanalyzer.analysis.energy_and_recovery.multicycle_analysis import run_multicycle_analysis as run_multicycle
    
    if verbose:
        print("\n" + "→" * 35)
        print("MULTICYCLE ANALYSIS")
        print("→" * 35)
    
    results = run_multicycle(config_path, verbose=verbose)
    return results


def run_all_energy_analyses(
    config_path: Path,
    analyses: list = None,
    verbose: bool = False
) -> dict:
    """
    Run selected energy and recovery analyses.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    analyses : list, optional
        List of analysis names to run. If None, run all implemented.
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Combined results from all analyses
    """
    if analyses is None:
        # Default: run all implemented analyses
        analyses = ['energy_absorption']
    
    results = {}
    
    if 'energy_absorption' in analyses:
        try:
            results['energy_absorption'] = run_absorption_analysis(config_path, verbose)
        except Exception as e:
            if verbose:
                print(f"⚠️  Energy absorption analysis failed: {e}")
            results['energy_absorption'] = {'error': str(e)}
    
    if 'multicycle' in analyses:
        try:
            results['multicycle'] = run_multicycle_analysis(config_path, verbose)
        except Exception as e:
            if verbose:
                print(f"⚠️  Multicycle analysis failed: {e}")
            results['multicycle'] = {'error': str(e)}
    
    return results


# ============================================================================
# Standalone execution
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Run energy and recovery analyses',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration folder or analysis_config.json'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print detailed progress'
    )
    
    # Individual analysis options
    parser.add_argument(
        '--absorption',
        action='store_true',
        help='Run only energy absorption analysis (SEA, volumetric energy)'
    )
    
    parser.add_argument(
        '--efficiency',
        action='store_true',
        help='Run only energy efficiency analysis'
    )
    
    parser.add_argument(
        '--recovery',
        action='store_true',
        help='Run only recovery analysis'
    )
    
    parser.add_argument(
        '--hysteresis',
        action='store_true',
        help='Run only hysteresis analysis'
    )
    
    parser.add_argument(
        '--multicycle',
        action='store_true',
        help='Run only multicycle analysis'
    )
    
    args = parser.parse_args()
    
    # Resolve config path
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    
    if not config_path.exists():
        print(f"❌ Error: Configuration path not found: {config_path}")
        sys.exit(1)
    
    # Determine which analyses to run
    analyses_to_run = []
    if args.absorption:
        analyses_to_run.append('energy_absorption')
    if args.efficiency:
        analyses_to_run.append('energy_efficiency')
    if args.recovery:
        analyses_to_run.append('recovery')
    if args.hysteresis:
        analyses_to_run.append('hysteresis')
    if args.multicycle:
        analyses_to_run.append('multicycle')
    
    # If no specific analysis selected, run all implemented
    if not analyses_to_run:
        analyses_to_run = None  # Will run all implemented
    
    print("=" * 70)
    print("ENERGY & RECOVERY ANALYSIS SUB-ORCHESTRATOR")
    print("=" * 70)
    
    if analyses_to_run:
        print(f"\nRunning: {', '.join(analyses_to_run)}")
    else:
        print("\nRunning: All implemented energy analyses")
    
    try:
        results = run_all_energy_analyses(
            config_path,
            analyses=analyses_to_run,
            verbose=args.verbose or True
        )
        
        print("\n" + "=" * 70)
        print("✓ ENERGY & RECOVERY ANALYSIS COMPLETE")
        print("=" * 70)
        
        # Count successful analyses
        successful = sum(1 for r in results.values() if 'error' not in r)
        total = len(results)
        print(f"\nCompleted {successful}/{total} analysis/analyses successfully")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
