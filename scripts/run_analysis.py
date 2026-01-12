#!/usr/bin/env python3
"""
Run Analysis Pipeline (Phase 2)

This script orchestrates the mechanical analysis pipeline for textile materials.
It extracts various mechanical parameters from test data including:
- Initial elastic modulus (E_init)
- Stiffness metrics
- Energy dissipation
- Cyclic behavior characteristics
- Anisotropy analysis
- Topology-dependent properties

Usage:
    # Run all analyses
    python scripts/run_analysis.py --config case-1
    # or full path
    python scripts/run_analysis.py --config configs/case-1/analysis_config.json
    
    # Run only specific analysis
    python scripts/run_analysis.py --config case-1 --initial_modulus
    
    # Run all stiffness analyses
    python scripts/run_analysis.py --config case-1 --stiffness
    
    # Run multiple specific analyses
    python scripts/run_analysis.py --config case-1 --initial_modulus --locking_strain
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any


REPO_ROOT = Path(__file__).resolve().parents[1]

# Core imports
from metatextile_mechanalyzer.core.sample_metadata import GetSampleMetadata

# Analysis utilities
from metatextile_mechanalyzer.analysis.utils.config_utils import (
    GetSampleTypes,
    GetData,
    GetOutputFolder
)


def create_parser():
    """
    Create argument parser with options for running specific analyses.
    
    This allows selective execution for debugging and development.
    """
    parser = argparse.ArgumentParser(
        description='Run mechanical analysis pipeline (Phase 2)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Required arguments
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration folder containing analysis_config.json'
    )
    
    # General options
    parser.add_argument(
        '--output',
        type=str,
        help='Optional output directory override'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    parser.add_argument(
        '--test-types',
        nargs='+',
        choices=['Breakage', 'Cycle', 'MultiCycles', 'Impact'],
        help='Specific test types to process (default: all)'
    )
    
    parser.add_argument(
        '--sample-types',
        nargs='+',
        help='Specific sample types to process (default: all)'
    )
    
    # ===== STIFFNESS ANALYSIS OPTIONS =====
    stiffness_group = parser.add_argument_group(
        'Stiffness Analysis',
        'Options for stiffness-related analyses'
    )
    
    stiffness_group.add_argument(
        '--stiffness',
        action='store_true',
        help='Run all stiffness analyses (initial_modulus, variation_modulus_analysis, ashby)'
    )
    
    stiffness_group.add_argument(
        '--initial-modulus',
        action='store_true',
        help='Extract initial elastic modulus (E_init) from linear region'
    )
    
    stiffness_group.add_argument(
        '--variation-modulus-analysis',
        action='store_true',
        help='Calculate tangent modulus evolution throughout deformation'
    )
    
    stiffness_group.add_argument(
        '--ashby',
        action='store_true',
        help='Generate Ashby material property charts (modulus vs density, etc.)'
    )
    
    stiffness_group.add_argument(
        '--load-bearing',
        action='store_true',
        help='Analyze load-bearing capacity and structural performance'
    )
    
    # ===== ENERGY & RECOVERY ANALYSIS OPTIONS =====
    energy_group = parser.add_argument_group(
        'Energy & Recovery Analysis',
        'Options for energy absorption and recovery analyses'
    )
    
    energy_group.add_argument(
        '--energy',
        action='store_true',
        help='Run all energy analyses (energy_absorption, multicycle)'
    )
    
    energy_group.add_argument(
        '--energy-absorption',
        action='store_true',
        help='Calculate energy absorption and SEA (Specific Energy Absorption)'
    )
    
    energy_group.add_argument(
        '--multicycle',
        action='store_true',
        help='Analyze multicycle behavior and cyclic degradation'
    )
    
    # ===== FRICTION ANALYSIS OPTIONS =====
    friction_group = parser.add_argument_group(
        'Friction Analysis',
        'Options for friction and damping analyses'
    )
    
    friction_group.add_argument(
        '--friction',
        action='store_true',
        help='Run friction analysis'
    )

    # ===== IMPACT ANALYSIS OPTIONS =====
    impact_group = parser.add_argument_group(
        'Impact Analysis',
        'Options for impact test analyses'
    )

    impact_group.add_argument(
        '--impact',
        action='store_true',
        help='Run all impact analyses (energy dissipation, force & efficiency, kinematic)'
    )

    impact_group.add_argument(
        '--impact-energy',
        action='store_true',
        help='Impact: Energy Dissipation Metrics'
    )

    impact_group.add_argument(
        '--impact-force-and-efficiency',
        action='store_true',
        help='Impact: Force and Structural Efficiency Metrics'
    )

    impact_group.add_argument(
        '--impact-kinematic',
        action='store_true',
        help='Impact: Kinematic and Rebound Metrics'
    )
    
    # ===== OUTPUT OPTIONS =====
    output_group = parser.add_argument_group(
        'Output Options',
        'Control what outputs are generated'
    )
    
    output_group.add_argument(
        '--no-plots',
        action='store_true',
        help='Disable diagnostic plot generation'
    )
    
    output_group.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save results to metadata (testing only)'
    )
    
    output_group.add_argument(
        '--export-excel',
        action='store_true',
        help='Export results to Excel'
    )
    
    output_group.add_argument(
        '--export-json',
        action='store_true',
        help='Export results to JSON'
    )
    
    return parser


def determine_analyses_to_run(args) -> Dict[str, List[str]]:
    """
    Determine which analyses to run based on command line arguments.
    
    Returns a dictionary organizing analyses by category:
    {
        'stiffness': ['initial_modulus', 'locking_strain', ...],
        'energy': [...],
        'friction': [...]
    }
    """
    analyses = {
        'stiffness': [],
        'energy': [],
        'friction': [],
        'impact': []
    }
    
    # Check if running all analyses (no specific flags)
    specific_flags = [
        args.stiffness, args.initial_modulus, args.variation_modulus_analysis, args.ashby, args.load_bearing,
        args.energy, args.energy_absorption, args.multicycle,
        args.friction,
        args.impact, args.impact_energy, args.impact_force_and_efficiency, args.impact_kinematic
    ]
    
    run_all = not any(specific_flags)
    
    # === STIFFNESS ===
    if run_all or args.stiffness:
        analyses['stiffness'] = [
            'initial_modulus',
            'variation_modulus_analysis',
            'ashby',
            'load_bearing'
        ]
    else:
        if args.initial_modulus:
            analyses['stiffness'].append('initial_modulus')
        if args.variation_modulus_analysis:
            analyses['stiffness'].append('variation_modulus_analysis')
        if args.ashby:
            analyses['stiffness'].append('ashby')
        if args.load_bearing:
            analyses['stiffness'].append('load_bearing')
    
    # === ENERGY ===
    if run_all or args.energy:
        analyses['energy'] = [
            'energy_absorption',
            'multicycle'
        ]
    else:
        if args.energy_absorption:
            analyses['energy'].append('energy_absorption')
        if args.multicycle:
            analyses['energy'].append('multicycle')
    
    # === FRICTION ===
    if run_all or args.friction:
        analyses['friction'] = ['friction_analysis']

    # === IMPACT ===
    if run_all or args.impact:
        analyses['impact'] = [
            'energy',
            'force_and_efficiency',
            'kinematic'
        ]
    else:
        if args.impact_energy:
            analyses['impact'].append('energy')
        if args.impact_force_and_efficiency:
            analyses['impact'].append('force_and_efficiency')
        if args.impact_kinematic:
            analyses['impact'].append('kinematic')
    
    return analyses


def print_analysis_plan(analyses: Dict[str, List[str]], verbose: bool = False):
    """Print which analyses will be run."""
    print("\n" + "=" * 70)
    print("ANALYSIS PLAN")
    print("=" * 70)
    
    total_count = sum(len(v) for v in analyses.values())
    
    if total_count == 0:
        print("\n⚠️  No analyses selected!")
        return
    
    for category, methods in analyses.items():
        if methods:
            print(f"\n{category.upper()}:")
            for method in methods:
                status = "✓" if verbose else "→"
                print(f"  {status} {method.replace('_', ' ').title()}")
    
    print(f"\nTotal: {total_count} analysis method(s)")
    print("=" * 70)


def run_stiffness_analyses(
    analyses: List[str],
    config_path: Path,
    args: argparse.Namespace
):
    """
    Run selected stiffness analyses.
    
    Calls the stiffness sub-orchestrator.
    """
    if not analyses:
        return {}
    
    # Import sub-orchestrator
    from metatextile_mechanalyzer.analysis.stiffness.run_stiffness_analysis import run_all_stiffness_analyses
    
    print("\n" + "=" * 70)
    print("STIFFNESS ANALYSIS")
    print("=" * 70)
    
    results = run_all_stiffness_analyses(
        config_path,
        analyses=analyses,
        verbose=args.verbose
    )
    
    return results


def run_energy_analyses(
    analyses: List[str],
    config_path: Path,
    args: argparse.Namespace
):
    """Run selected energy/recovery analyses."""
    if not analyses:
        return {}
    
    print("\n" + "=" * 70)
    print("ENERGY & RECOVERY ANALYSIS")
    print("=" * 70)
    
    # Import and call the sub-orchestrator
    from metatextile_mechanalyzer.analysis.energy_and_recovery.run_energy_and_recovery_analysis import run_all_energy_analyses
    
    try:
        results = run_all_energy_analyses(
            config_path,
            analyses=analyses,
            verbose=args.verbose
        )
        return results
    except Exception as e:
        print(f"⚠️  Energy analysis error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return {}


def run_friction_analyses(
    analyses: List[str],
    config_path: Path,
    args: argparse.Namespace
):
    """Run selected friction analyses."""
    if not analyses:
        return {}
    
    print("\n" + "=" * 70)
    print("FRICTION ANALYSIS")
    print("=" * 70)
    
    # Import and call the sub-orchestrator
    from metatextile_mechanalyzer.analysis.friction.run_friction_analysis import run_all_friction_analyses
    
    try:
        results = run_all_friction_analyses(
            config_path,
            analyses=analyses,
            verbose=args.verbose
        )
        return results
    except Exception as e:
        print(f"⚠️  Friction analysis error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return {}


def run_impact_analyses(
    analyses: List[str],
    config_path: Path,
    args: argparse.Namespace
):
    """Run selected impact analyses."""
    if not analyses:
        return {}

    print("\n" + "=" * 70)
    print("IMPACT ANALYSIS")
    print("=" * 70)

    from metatextile_mechanalyzer.analysis.impact.impact_analysis import run_all_impact_analyses

    try:
        return run_all_impact_analyses(
            config_path,
            analyses=analyses,
            verbose=args.verbose,
            no_plots=args.no_plots,
        )
    except Exception as e:
        print(f"⚠️  Impact analysis error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return {}


def main():
    # Parse arguments
    parser = create_parser()
    args = parser.parse_args()
    
    # Resolve config path
    config_path = Path(args.config)
    if not config_path.is_absolute() and not config_path.exists():
        configs_dir = REPO_ROOT / 'configs'

        if (configs_dir / config_path / 'analysis_config.json').exists():
            config_path = configs_dir / config_path
        elif (configs_dir / config_path).exists():
            config_path = configs_dir / config_path
        elif (Path.cwd() / config_path).exists():
            config_path = Path.cwd() / config_path

    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    
    # Find analysis_config.json
    if config_path.is_dir():
        analysis_config_file = config_path / 'analysis_config.json'
    else:
        analysis_config_file = config_path
        config_path = config_path.parent
    
    if not analysis_config_file.exists():
        print(f"❌ Error: Configuration file not found: {analysis_config_file}")
        sys.exit(1)
    
    # Print header
    print("=" * 70)
    print("TEXTILE MECHANICAL ANALYSIS PIPELINE")
    print("=" * 70)
    print(f"\nConfiguration: {config_path.name}")
    print(f"Config file: {analysis_config_file.name}")
    
    # Determine which analyses to run
    analyses_to_run = determine_analyses_to_run(args)
    
    # Print analysis plan
    print_analysis_plan(analyses_to_run, verbose=args.verbose)
    
    # Load sample types and data info
    try:
        sample_types = GetSampleTypes(analysis_config_file)
        print(f"\nSample types found: {len(sample_types)}")
        if args.verbose:
            for st in sample_types:
                print(f"  - {st}")
    except Exception as e:
        print(f"\n❌ Error loading configuration: {e}")
        sys.exit(1)
    
    # Run analyses
    all_results = {}
    try:
        all_results['stiffness'] = run_stiffness_analyses(
            analyses_to_run['stiffness'], 
            analysis_config_file, 
            args
        )
        all_results['energy'] = run_energy_analyses(
            analyses_to_run['energy'], 
            analysis_config_file, 
            args
        )
        all_results['friction'] = run_friction_analyses(
            analyses_to_run['friction'], 
            analysis_config_file, 
            args
        )
        all_results['impact'] = run_impact_analyses(
            analyses_to_run['impact'],
            analysis_config_file,
            args
        )
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    # Summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    
    total_methods = sum(len(v) for v in analyses_to_run.values())
    print(f"\nRan {total_methods} analysis method(s)")
    
    if not args.no_save:
        print("✓ Results saved to metadata")
    
    if not args.no_plots:
        output_folder = GetOutputFolder(analysis_config_file)
        print(f"✓ Diagnostic plots saved to: {output_folder}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
