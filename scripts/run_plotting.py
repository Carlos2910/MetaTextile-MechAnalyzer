#!/usr/bin/env python3
"""
Launcher script for the textile curve plotting system.

This script generates test curve plots and launches an interactive ROI selector
for defining E_init extraction regions. After plotting, it automatically generates
roi_config.json, sample_metadata.json, and analysis_config.json.

RATIONALE:
The plotting pipeline follows a progressive refinement workflow designed to:
1. Visualize data first to catch quality issues early
2. Extract metadata automatically from filenames to reduce manual work
3. Use interactive ROI selection with real-time E_init feedback for accuracy
4. Generate all analysis configs automatically to ensure consistency

This eliminates the error-prone process of manually creating multiple interdependent
configuration files, replacing it with a single command that produces validated,
analysis-ready configurations.

Workflow:
    1. Plot test curves (Breakage, Cycle, MultiCycles)
    2. Launch interactive ROI selector for E_init regions
    3. Generate configuration files for analysis phase

Usage:
    # Generate default configuration
    python run_plotting.py --save-default-config
    
    # Generate configuration with custom name
    python run_plotting.py --save-default-config my_study
    
    # Run plotting with config file (new folder structure)
    python scripts/run_plotting.py --config case-1
    # or full path
    python scripts/run_plotting.py --config configs/case-1/plot_config.json
    
    # Run plotting with config file (old naming)
    python scripts/run_plotting.py --config architected_plot_config.json
    
    # Skip ROI selection (use previous ROI config)
    python scripts/run_plotting.py --config case-1 --skip-roi
    
    # Use per-sample ROI mode (individual ROI for each sample)
    python scripts/run_plotting.py --config case-1 --roi-mode per_sample
    
    # Use per-type ROI mode (one ROI per sample type, default)
    python scripts/run_plotting.py --config case-1 --roi-mode per_type
    
    # Change E_init calculation method
    python scripts/run_plotting.py --config case-1 --e-init-method regression  # Use all points
    python scripts/run_plotting.py --config case-1 --e-init-method endpoints   # Use first/last points (default)
    
    # Skip auto-config generation
    python scripts/run_plotting.py --config case-1 --no-auto-generate

Note: Stats plotting has been moved to the analysis phase (run_analysis.py)
"""

import sys
import argparse
from pathlib import Path

def _get_plot_main():
    from metatextile_mechanalyzer.plotting.plot_tests import main as plot_main

    return plot_main


REPO_ROOT = Path(__file__).resolve().parents[1]

def check_metadata_equivalent_areas(metadata_path: Path) -> bool:
    """Check if all sample types have equivalent_area defined.
    
    Args:
        metadata_path: Path to sample_metadata.json
        
    Returns:
        True if all samples have equivalent_area, False otherwise
    """
    try:
        import json
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        if 'samples' not in metadata:
            return False
        
        missing = []
        for sample_id, data in metadata['samples'].items():
            equiv_area = data.get('equivalent_area')
            if equiv_area is None or equiv_area <= 0:
                missing.append(sample_id)
        
        if missing:
            print(f"\n⚠ Missing equivalent_area for: {', '.join(missing)}")
            return False
        
        return True
        
    except Exception as e:
        print(f"Error checking metadata: {e}")
        return False

def main():
    """Main launcher with curve plotting, ROI selection, and auto-config generation."""
    # Check custom flags
    auto_generate = '--no-auto-generate' not in sys.argv
    skip_roi = '--skip-roi' in sys.argv
    
    # Check ROI mode (per_type or per_sample)
    roi_mode = 'per_type'  # default
    if '--roi-mode' in sys.argv:
        mode_idx = sys.argv.index('--roi-mode')
        if mode_idx + 1 < len(sys.argv):
            roi_mode = sys.argv[mode_idx + 1]
            sys.argv.pop(mode_idx)  # Remove --roi-mode
            sys.argv.pop(mode_idx)  # Remove the mode value
    
    # Check E_init calculation method (endpoints or regression)
    e_init_method = 'endpoints'  # default (more robust for noisy textile data)
    if '--e-init-method' in sys.argv:
        method_idx = sys.argv.index('--e-init-method')
        if method_idx + 1 < len(sys.argv):
            e_init_method = sys.argv[method_idx + 1]
            if e_init_method not in ['endpoints', 'regression']:
                print(f"\n⚠ Warning: Invalid e_init_method '{e_init_method}', using 'endpoints'")
                e_init_method = 'endpoints'
            sys.argv.pop(method_idx)  # Remove --e-init-method
            sys.argv.pop(method_idx)  # Remove the method value
    
    # Remove custom flags before passing to plot_main
    if not auto_generate:
        sys.argv.remove('--no-auto-generate')
    if skip_roi:
        sys.argv.remove('--skip-roi')
    
    # Run curve plotting (no stats)
    print("\n" + "="*70)
    print("Phase 1A: Curve Plotting")
    print("="*70)
    _get_plot_main()()
    
    # Auto-generate configs if enabled and not --save-default-config
    if auto_generate and '--save-default-config' not in sys.argv and not any('--list-palettes' in arg for arg in sys.argv):
        # Extract config path from arguments
        if '--config' in sys.argv:
            config_idx = sys.argv.index('--config')
            if config_idx + 1 < len(sys.argv):
                config_arg = sys.argv[config_idx + 1]
                
                # Determine config path - support multiple formats:
                # 1. Full path: configs/case-1/plot_config.json
                # 2. Folder name: case-1 (looks for configs/case-1/plot_config.json)
                config_path = Path(config_arg)
                configs_dir = REPO_ROOT / 'configs'
                
                # Try to find the config file
                if not config_path.is_absolute():
                    # Check if it's a folder name (current structure)
                    if (configs_dir / config_arg / 'plot_config.json').exists():
                        config_path = configs_dir / config_arg / 'plot_config.json'
                    # Check if it's a direct path in configs (file)
                    elif (configs_dir / config_arg).exists() and (configs_dir / config_arg).is_file():
                        config_path = configs_dir / config_arg
                    # Try current directory (folder)
                    elif (Path.cwd() / config_arg / 'plot_config.json').exists():
                        config_path = Path.cwd() / config_arg / 'plot_config.json'
                    # Check if config_arg is already a full relative path (file)
                    elif config_path.exists() and config_path.is_file():
                        config_path = config_path
                    # Try current directory (file)
                    elif (Path.cwd() / config_arg).exists() and (Path.cwd() / config_arg).is_file():
                        config_path = Path.cwd() / config_arg
                    else:
                        # Config file not found
                        config_path = None

                
                if config_path and config_path.exists():
                    # PHASE 1B: Generate metadata FIRST (required for E_init calculation)
                    if not skip_roi:
                        # Determine metadata path
                        if config_path.name == 'plot_config.json':
                            metadata_path = config_path.parent / 'sample_metadata.json'
                        else:
                            metadata_path = config_path.parent / config_path.name.replace('_plot_config.json', '_sample_metadata.json')
                        
                        # Check if metadata already exists with all equivalent areas
                        metadata_exists = metadata_path.exists()
                        metadata_complete = False
                        
                        if metadata_exists:
                            metadata_complete = check_metadata_equivalent_areas(metadata_path)
                            if metadata_complete:
                                print("\n" + "="*70)
                                print("Phase 1B: Sample Metadata Check")
                                print("="*70)
                                print(f"✓ Found existing metadata: {metadata_path.name}")
                                print("✓ All equivalent_area values present")
                                print("✓ Skipping metadata generation")
                        
                        # Only generate if metadata doesn't exist or is incomplete
                        if not metadata_exists or not metadata_complete:
                            print("\n" + "="*70)
                            print("Phase 1B: Auto-Generating Sample Metadata (Pre-ROI)")
                            print("="*70)
                            print("Note: Metadata must be created first to enable E_init calculation")
                        
                            try:
                                from metatextile_mechanalyzer.core.auto_config_generator import auto_generate_configs
                                
                                # Generate initial metadata (without ROI config yet)
                                sample_metadata_path, _ = auto_generate_configs(
                                    plot_config_path=config_path,
                                    roi_config_path=None,
                                    output_dir=None,
                                    generate_analysis_config=False
                                )
                                
                                print(f"\n✓ Sample metadata created: {sample_metadata_path}")
                                
                                # Check if all equivalent_area values are present
                                metadata_complete = check_metadata_equivalent_areas(sample_metadata_path)
                                
                                if not metadata_complete:
                                    print("\n" + "="*70)
                                    print("⚠ ACTION REQUIRED: Missing Equivalent Areas")
                                    print("="*70)
                                    print(f"\nPlease edit: {sample_metadata_path}")
                                    print("\nAdd 'equivalent_area' (in mm²) for each sample type.")
                                    print("Required for E_init calculation in ROI selector.\n")
                                    print("Example:")
                                    print('  "W6_100": {')
                                    print('    "equivalent_area": 34.42,  ← ADD THIS')
                                    print('    ...')
                                    print("  }")
                                    print("\n" + "="*70)
                                    
                                    input("\nPress ENTER after adding all equivalent_area values...")
                                    
                                    # Re-check
                                    metadata_complete = check_metadata_equivalent_areas(sample_metadata_path)
                                    if not metadata_complete:
                                        print("\n✗ ERROR: Still missing equivalent_area values!")
                                        print("Cannot proceed with E_init calculation.")
                                        return
                                    
                                    print("\n✓ All equivalent_area values confirmed!")
                                else:
                                    print("✓ All equivalent_area values present")
                                
                            except Exception as e:
                                print(f"\n⚠ Warning: Could not auto-generate metadata: {e}")
                                import traceback
                                traceback.print_exc()
                                metadata_path = None
                    
                    # PHASE 1C: Interactive ROI Selection with E_init calculation
                    if not skip_roi:
                        print("\n" + "="*70)
                        print("Phase 1C: Interactive ROI Selection + E_init Calculation")
                        print("="*70)
                        print("• Adjust ROI boundaries for linear region")
                        print("• E_init calculated and displayed in real-time")
                        print("• Results saved to roi_config.json and sample_metadata.json")
                        print("(Close window when done)")
                        
                        try:
                            from metatextile_mechanalyzer.core.interactive_roi_selector import InteractiveROISelector
                            import json
                            
                            # Load plot config
                            with open(config_path, 'r') as f:
                                plot_config = json.load(f)
                            
                            data_folder = Path(plot_config['data_folder'])
                            sample_types = []
                            for group in plot_config.get('type_groups', []):
                                sample_types.extend(group.get('types', []))
                            
                            # Determine output paths
                            if config_path.name == 'plot_config.json':
                                roi_config_path = config_path.parent / 'roi_config.json'
                                metadata_path = config_path.parent / 'sample_metadata.json'
                            else:
                                roi_config_path = config_path.parent / config_path.name.replace('_plot_config.json', '_roi_config.json')
                                metadata_path = config_path.parent / config_path.name.replace('_plot_config.json', '_sample_metadata.json')
                            
                            metadata_for_roi = str(metadata_path) if metadata_path.exists() else None
                            
                            # Run ROI selector with E_init calculation
                            selector = InteractiveROISelector(
                                data_folder=str(data_folder),
                                sample_types=sample_types,
                                output_path=str(roi_config_path),
                                mode=roi_mode,
                                metadata_path=metadata_for_roi,
                                e_init_method=e_init_method
                            )
                            roi_config = selector.run()
                            
                            print(f"\n✓ ROI config saved: {roi_config_path}")
                            if metadata_for_roi:
                                print(f"✓ E_init saved to: {metadata_path}")
                            
                        except Exception as e:
                            print(f"\n⚠ Warning: ROI selector error: {e}")
                            import traceback
                            traceback.print_exc()
                            roi_config_path = None
                    
                    # PHASE 1D: Generate final analysis config (with ROI config now available)
                    print("\n" + "="*70)
                    print("Phase 1D: Generating Analysis Configuration")
                    print("="*70)
                    
                    try:
                        from metatextile_mechanalyzer.core.auto_config_generator import auto_generate_configs
                        
                        # Determine paths
                        if config_path.name == 'plot_config.json':
                            roi_config_path = config_path.parent / 'roi_config.json' if not skip_roi else None
                        else:
                            roi_config_path = config_path.parent / config_path.name.replace('_plot_config.json', '_roi_config.json') if not skip_roi else None
                        
                        # Generate final configs (metadata already exists, just update analysis config)
                        sample_metadata_path, analysis_config_path = auto_generate_configs(
                            plot_config_path=config_path,
                            roi_config_path=roi_config_path,
                            output_dir=None,
                            generate_analysis_config=True  # Now generate analysis config
                        )
                        
                        print("\n" + "="*70)
                        print("✓ Phase 1 Complete!")
                        print("="*70)
                        print(f"\nGenerated files:")
                        print(f"  1. Sample Metadata: {sample_metadata_path.name} (with E_init)")
                        if not skip_roi:
                            print(f"  2. ROI Config: {roi_config_path.name}")
                        print(f"  3. Analysis Config: {analysis_config_path.name if analysis_config_path else 'N/A'}")
                        print(f"\nNext steps:")
                        print(f"  1. Review sample metadata for completeness")
                        if analysis_config_path:
                            print(f"  2. Run analysis: python scripts/run_analysis.py --config {analysis_config_path.name}")
                        
                    except Exception as e:
                        print(f"\n⚠ Warning: Could not auto-generate configs: {e}")
                        import traceback
                        traceback.print_exc()
                
                elif config_path is None:
                    print(f"\n⚠ Warning: Config file not found: {config_arg}")
                    print("\nSearched in:")
                    print(f"  - {configs_dir / config_arg / 'plot_config.json'}")
                    print(f"  - {configs_dir / config_arg}")
                    print(f"  - {Path.cwd() / config_arg / 'plot_config.json'}")
                    print(f"  - {Path.cwd() / config_arg}")


if __name__ == '__main__':
    main()
