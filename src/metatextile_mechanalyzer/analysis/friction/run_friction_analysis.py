"""
Friction Analysis Sub-Orchestrator

Coordinates friction analysis including:
- Contact site analysis
- Energy dissipation per cycle
- Frictional synergy metrics
- Topological locking efficiency

Can be run standalone or called from main orchestrator.

Usage:
    # Run friction analysis
    python -m metatextile_mechanalyzer.analysis.friction.run_friction_analysis --config case-1
"""

from pathlib import Path
import argparse


def run_all_friction_analyses(
    config_path: Path,
    analyses: list = None,
    verbose: bool = False
) -> dict:
    """
    Run friction analysis.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    analyses : list, optional
        List of analysis names to run (for compatibility, not used)
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Friction analysis results
    """
    from metatextile_mechanalyzer.analysis.friction.friction_analysis import run_friction_analysis
    
    if verbose:
        print("\n" + "→" * 35)
        print("FRICTION ANALYSIS")
        print("→" * 35)
    
    friction_results = run_friction_analysis(config_path, verbose=verbose)
    
    return {'friction_analysis': friction_results}


# ============================================================================
# Standalone execution
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Run friction analysis',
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
    
    args = parser.parse_args()
    
    # Resolve config path
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    
    if not config_path.exists():
        print(f"❌ Error: Configuration path not found: {config_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("FRICTION ANALYSIS")
    print("=" * 70)
    
    try:
        results = run_all_friction_analyses(
            config_path,
            analyses=['friction_analysis'],
            verbose=args.verbose or True
        )
        
        print("\n" + "=" * 70)
        print("✓ FRICTION ANALYSIS COMPLETE")
        print("=" * 70)
        print(f"\nCompleted {len(results)} analysis/analyses")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
