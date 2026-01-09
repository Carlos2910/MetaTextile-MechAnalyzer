"""
Stiffness Analysis Sub-Orchestrator

Coordinates all stiffness-related analyses:
- Initial modulus
- Locking strain
- Stiffness contrast
- Tangent modulus evolution

Can be run standalone or called from main orchestrator.

Usage:
    # Run all stiffness analyses
    python -m metatextile_mechanalyzer.analysis.stiffness.run_stiffness_analysis --config case-1
    
    # Run only initial modulus
    python -m metatextile_mechanalyzer.analysis.stiffness.run_stiffness_analysis --config case-1 --initial-modulus
"""

from pathlib import Path
import argparse


def run_initial_modulus(config_path: Path, verbose: bool = False):
    """Run initial modulus analysis."""
    from metatextile_mechanalyzer.analysis.stiffness.initial_modulus import run_initial_modulus_analysis
    
    if verbose:
        print("\n" + "→" * 35)
        print("INITIAL MODULUS")
        print("→" * 35)
    
    results = run_initial_modulus_analysis(config_path, verbose=verbose)
    return results


def run_variation_modulus_analysis(config_path: Path, verbose: bool = False):
    """Run modulus variation analysis."""
    from metatextile_mechanalyzer.analysis.stiffness.modulus_variation_analysis import run_modulus_variation_analysis
    
    if verbose:
        print("\n" + "→" * 35)
        print("MODULUS VARIATION ANALYSIS")
        print("→" * 35)
    
    results = run_modulus_variation_analysis(config_path, verbose=verbose)
    return results


def run_ashby_analysis(config_path: Path, verbose: bool = False):
    """Run Ashby analysis for material property charts."""
    from metatextile_mechanalyzer.analysis.stiffness.ashby_analysis import run_ashby_analysis as run_ashby
    
    if verbose:
        print("\n" + "→" * 35)
        print("ASHBY ANALYSIS")
        print("→" * 35)
    
    results = run_ashby(config_path, verbose=verbose)
    return results


def run_load_bearing(config_path: Path, verbose: bool = False):
    """Run load-bearing capacity analysis for both modes."""
    from metatextile_mechanalyzer.analysis.stiffness.load_bearing import run_load_bearing_analysis
    
    if verbose:
        print("\n" + "→" * 35)
        print("LOAD-BEARING ANALYSIS")
        print("→" * 35)
    
    # Run analysis with Breakage + Cycle tests
    if verbose:
        print("\n  Running analysis with Breakage + Cycle tests...")
    results_combined = run_load_bearing_analysis(config_path, verbose=verbose, include_breakage=True)
    
    # Run analysis with Cycle tests only
    if verbose:
        print("\n  Running analysis with Cycle tests only...")
    results_cycle = run_load_bearing_analysis(config_path, verbose=verbose, include_breakage=False)
    
    # Return both results
    return {
        'combined': results_combined,
        'cycle_only': results_cycle
    }


def run_all_stiffness_analyses(
    config_path: Path,
    analyses: list = None,
    verbose: bool = False
) -> dict:
    """
    Run selected stiffness analyses.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    analyses : list, optional
        List of analysis names to run. If None, run all.
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Combined results from all analyses
    """
    if analyses is None:
        analyses = ['initial_modulus', 'locking_strain', 'stiffness_contrast', 
                   'variation_modulus_analysis', 'ashby', 'load_bearing']
    
    results = {}
    
    if 'initial_modulus' in analyses:
        results['initial_modulus'] = run_initial_modulus(config_path, verbose)
    
    if 'variation_modulus_analysis' in analyses:
        results['variation_modulus_analysis'] = run_variation_modulus_analysis(config_path, verbose)
    
    if 'ashby' in analyses:
        results['ashby'] = run_ashby_analysis(config_path, verbose)
    
    if 'load_bearing' in analyses:
        results['load_bearing'] = run_load_bearing(config_path, verbose)
    
    return results


# ============================================================================
# Standalone execution
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Run stiffness analyses',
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
        '--initial-modulus',
        action='store_true',
        help='Run only initial modulus analysis'
    )
    
    parser.add_argument(
        '--variation-modulus-analysis',
        action='store_true',
        help='Run only modulus variation analysis'
    )
    
    parser.add_argument(
        '--ashby',
        action='store_true',
        help='Run only Ashby analysis (material property charts)'
    )
    
    parser.add_argument(
        '--load-bearing',
        action='store_true',
        help='Run only load-bearing capacity analysis'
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
    if args.initial_modulus:
        analyses_to_run.append('initial_modulus')
    if args.variation_modulus_analysis:
        analyses_to_run.append('variation_modulus_analysis')
    if args.ashby:
        analyses_to_run.append('ashby')
    if args.load_bearing:
        analyses_to_run.append('load_bearing')
    
    # If no specific analysis selected, run all
    if not analyses_to_run:
        analyses_to_run = None  # Will run all
    
    print("=" * 70)
    print("STIFFNESS ANALYSIS SUB-ORCHESTRATOR")
    print("=" * 70)
    
    if analyses_to_run:
        print(f"\nRunning: {', '.join(analyses_to_run)}")
    else:
        print("\nRunning: All stiffness analyses")
    
    try:
        results = run_all_stiffness_analyses(
            config_path,
            analyses=analyses_to_run,
            verbose=args.verbose or True
        )
        
        print("\n" + "=" * 70)
        print("✓ STIFFNESS ANALYSIS COMPLETE")
        print("=" * 70)
        print(f"\nCompleted {len(results)} analysis/analyses")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
