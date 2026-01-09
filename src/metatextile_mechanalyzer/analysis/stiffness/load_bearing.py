"""
Load-Bearing Analysis for Textile Metamaterials
================================================

This module analyzes the load-bearing capacity and structural performance
of textile metamaterials under compression.

Analyzes the mean load per unit cell achieved until max cycle strains,
showing load-bearing capacity normalized by the number of unit cells.

Analysis includes:
- Maximum load capacity per unit cell
- Load distribution across sample types
- Statistical analysis with deviations
- Bar, box, and violin plots

Usage:
    python scripts/run_analysis.py --config configs/case-1 --stiffness
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import re

from metatextile_mechanalyzer.core.json_utils import load_json, save_analysis_results
from metatextile_mechanalyzer.core.sample_metadata import (
    GetSampleMetadata,
    AddSampleMetadataProperty,
    GetSampleTypeRepresentativeColor,
)
from metatextile_mechanalyzer.analysis.utils.config_utils import GetSampleTypes, get_plot_style
from metatextile_mechanalyzer.analysis.utils.output_utils import get_analysis_output_folder, save_figure
from metatextile_mechanalyzer.analysis.utils.plot_utils import create_statistical_plots


def load_truncated_data(data_folder: Path, sample_type: str, include_breakage: bool = True) -> List[Tuple[str, pd.DataFrame, str]]:
    """
    Load Breakage and Cycle test data truncated to max cycle strains.
    
    This mimics the logic from metatextile_mechanalyzer.core.interactive_roi_selector.load_test_data
    
    Parameters
    ----------
    data_folder : Path
        Path to data folder containing csvs/Breakage and csvs/Cycle
    sample_type : str
        Sample type to load (e.g., "AL6-4x4", "W6_100")
    include_breakage : bool, default=True
        If True, loads both Breakage and Cycle tests
        If False, loads only Cycle tests
        
    Returns
    -------
    data_list : list of tuples
        List of (label, dataframe, sample_name) tuples
    """
    data_list = []
    
    if not data_folder.exists():
        print(f"Warning: csvs folder not found: {data_folder}")
        return data_list
    
    # Load Breakage tests only if requested
    if include_breakage:
        breakage_folder = data_folder / "Breakage"
        if breakage_folder.exists():
            for csv_file in sorted(breakage_folder.glob("*.csv")):
                filename_base = csv_file.stem.replace('-results', '')
                
                if '-#' in filename_base:
                    file_sample_type = filename_base.split('-#')[0]
                    sample_name = filename_base
                else:
                    file_sample_type = re.sub(r'_ensayo\d+$', '', filename_base)
                    file_sample_type = re.sub(r'_test\d+$', '', file_sample_type)
                    sample_name = filename_base
                
                if file_sample_type == sample_type:
                    try:
                        df = pd.read_csv(csv_file)
                        if '(mm/mm)' in df.columns and '(N normalized)' in df.columns:
                            label = f"Breakage: {csv_file.stem.replace('-results', '')}"
                            data_list.append((label, df, sample_name))
                    except Exception as e:
                        print(f"Error loading {csv_file}: {e}")
    
    # Load Cycle tests and find max cycle strain
    cycle_folder = data_folder / "Cycle"
    max_cycle_strain = 0
    
    if cycle_folder.exists():
        # First pass: find maximum cycle strain
        for csv_file in sorted(cycle_folder.glob("*.csv")):
            filename_base = csv_file.stem.replace('-results', '')
            
            if '-#' in filename_base:
                file_sample_type = filename_base.split('-#')[0]
            else:
                file_sample_type = re.sub(r'_ensayo\d+$', '', filename_base)
                file_sample_type = re.sub(r'_test\d+$', '', file_sample_type)
            
            if file_sample_type == sample_type:
                try:
                    df = pd.read_csv(csv_file)
                    if '(mm/mm)' in df.columns:
                        max_strain = df['(mm/mm)'].max()
                        max_cycle_strain = max(max_cycle_strain, max_strain)
                except Exception as e:
                    pass
        
        # Second pass: load cycle data
        for csv_file in sorted(cycle_folder.glob("*.csv")):
            filename_base = csv_file.stem.replace('-results', '')
            
            if '-#' in filename_base:
                file_sample_type = filename_base.split('-#')[0]
                sample_name = filename_base
            else:
                file_sample_type = re.sub(r'_ensayo\d+$', '', filename_base)
                file_sample_type = re.sub(r'_test\d+$', '', file_sample_type)
                sample_name = filename_base
            
            if file_sample_type == sample_type:
                try:
                    df = pd.read_csv(csv_file)
                    if '(mm/mm)' in df.columns and '(N normalized)' in df.columns:
                        label = f"Cycle: {csv_file.stem.replace('-results', '')}"
                        data_list.append((label, df, sample_name))
                except Exception as e:
                    print(f"Error loading {csv_file}: {e}")
    
    # Truncate Breakage curves to max cycle strain + 5% tolerance (only if Breakage tests were loaded)
    if include_breakage and max_cycle_strain > 0:
        truncate_strain = max_cycle_strain 
        
        for i, (label, df, sname) in enumerate(data_list):
            if label.startswith("Breakage"):
                df_truncated = df[df['(mm/mm)'] <= truncate_strain].copy()
                data_list[i] = (label, df_truncated, sname)
    
    return data_list


def calculate_max_load(
    data_folder: Path,
    sample_type: str,
    total_unit_cells: float = 1.0,
    normalize_per_cell: bool = False,
    include_breakage: bool = True
) -> Tuple[float, float, List[float]]:
    """
    Calculate mean and std of max load for a sample type.
    
    Can return either total maximum load or load normalized per unit cell,
    based on the normalize_per_cell parameter.
    
    Parameters
    ----------
    data_folder : Path
        Path to data folder
    sample_type : str
        Sample type name
    total_unit_cells : float, default=1.0
        Total number of unit cells in the sample
        Only used when normalize_per_cell=True
    normalize_per_cell : bool, default=False
        If True, normalizes load by dividing by total_unit_cells
        If False, returns total maximum load
    include_breakage : bool, default=True
        If True, includes both Breakage and Cycle tests
        If False, includes only Cycle tests
        
    Returns
    -------
    mean_load : float
        Mean maximum load (total or per unit cell depending on normalize_per_cell)
    std_load : float
        Standard deviation of maximum load
    all_loads : list
        List of all maximum load values
    """
    data_list = load_truncated_data(data_folder, sample_type, include_breakage)
    
    if not data_list:
        return 0.0, 0.0, []
    
    # Check if normalization is requested with invalid unit cells
    if normalize_per_cell and total_unit_cells <= 0:
        return 0.0, 0.0, []
    
    max_loads = []
    for label, df, sample_name in data_list:
        if '(N normalized)' in df.columns and len(df) > 0:
            max_load = df['(N normalized)'].max()
            
            # Normalize by unit cells if requested
            if normalize_per_cell:
                max_load = max_load / total_unit_cells
            
            max_loads.append(max_load)
    
    if not max_loads:
        return 0.0, 0.0, []
    
    mean_load = np.mean(max_loads)
    std_load = np.std(max_loads) if len(max_loads) > 1 else 0.0
    
    return mean_load, std_load, max_loads


def _create_cooperative_strengthening_plot(
    sample_types: List[str],
    mean_loads: np.ndarray,
    std_loads: np.ndarray,
    all_sample_loads: Dict[str, List[float]],
    sample_colors: List[str],
    sample_metadata_path: Path,
    plot_style: Dict,
    ylabel: str = 'Load Capacity per Unit Cell (N)',
    title_prefix: str = 'Cooperative Strengthening Trend',
    custom_x_values: Optional[np.ndarray] = None,
    xlabel: str = 'Total Number of Unit Cells'
) -> Optional[tuple]:
    """
    Create Cooperative Strengthening Trend plot.
    
    Shows load capacity per unit cell vs. number of unit cells with:
    - Trendline connecting means
    - Scatter points for individual tests
    
    Parameters
    ----------
    sample_types : List[str]
        List of sample type names
    mean_loads : np.ndarray
        Mean load per unit cell for each sample type (can be normalized)
    std_loads : np.ndarray
        Standard deviation for each sample type (can be normalized)
    all_sample_loads : Dict[str, List[float]]
        All individual load measurements per sample type (can be normalized)
    sample_colors : List[str]
        Color for each sample type
    sample_metadata_path : Path
        Path to sample metadata
    plot_style : Dict
        Plot styling configuration
    ylabel : str, optional
        Label for y-axis (default: 'Load Capacity per Unit Cell (N)')
    title_prefix : str, optional
        Prefix for plot title (default: 'Cooperative Strengthening Trend')
    custom_x_values : np.ndarray, optional
        Custom x-axis values to use instead of unit cells from metadata
    xlabel : str, optional
        Label for x-axis (default: 'Total Number of Unit Cells')
        
    Returns
    -------
    tuple : (fig, ax, baseline_value, sorted_cells, sorted_means) or None
        The created figure, axes, baseline value, sorted x values, and sorted means
    """
    import matplotlib.pyplot as plt
    
    # Get x values: either custom or unit cells from metadata
    if custom_x_values is not None:
        x_values = custom_x_values
    else:
        # Get unit cell counts for each sample
        x_values = []
        for sample_type in sample_types:
            metadata = GetSampleMetadata(sample_type, sample_metadata_path)
            n_cells = metadata.get('total_unit_cells', None)
            
            if n_cells is None:
                return None
            
            x_values.append(n_cells)
    
    x_values = np.array(x_values)
    baseline_load = None
    baseline_value = None
    
    # Check if this is the single unit cell baseline (W6_100) - only if using unit cells
    if custom_x_values is None:
        for i, sample_type in enumerate(sample_types):
            metadata = GetSampleMetadata(sample_type, sample_metadata_path)
            n_cells = metadata.get('total_unit_cells', None)
            if n_cells == 1:
                baseline_load = mean_loads[i]
                baseline_value = mean_loads[i]
                break
    else:
        # For custom x values, use the first value as baseline
        baseline_value = mean_loads[0]
    
    if baseline_load is None and custom_x_values is None:
        print("⚠ Warning: No single unit cell baseline found (W6_100)")
        # Use the minimum as baseline
        baseline_value = np.min(mean_loads)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Sort by x values for proper trendline
    sorted_indices = np.argsort(x_values)
    sorted_x_values = x_values[sorted_indices]
    sorted_means = mean_loads[sorted_indices]
    sorted_stds = std_loads[sorted_indices]
    sorted_types = [sample_types[i] for i in sorted_indices]
    sorted_colors = [sample_colors[i] for i in sorted_indices]
    
    # Plot trendline connecting means
    ax.plot(sorted_x_values, sorted_means, 'k-', linewidth=2, zorder=3, marker='o', markersize=8)
    
    # Add error bars
    ax.errorbar(sorted_x_values, sorted_means, yerr=sorted_stds, 
                fmt='none', ecolor='black', capsize=5, capthick=2, 
                alpha=0.5, zorder=3)
    
    # Scatter individual test points
    for i, sample_type in enumerate(sorted_types):
        if sample_type in all_sample_loads:
            loads = all_sample_loads[sample_type]
            x_val = sorted_x_values[i]
            color = sorted_colors[i]
            
            # Add small jitter to x-position for visibility
            #jitter = np.random.normal(0, 0.15, len(loads))
            x_positions = np.full(len(loads), x_val) 
            
            # Add label only for the first scatter point of each sample type to appear in legend
            ax.scatter(x_positions, loads, c=color, s=80, alpha=0.6, 
                      edgecolors='black', linewidth=0.5, zorder=4,
                      label=sample_type)
    
    # Formatting
    ax.set_xlabel(xlabel, 
                  fontsize=plot_style['label_size'], 
                  fontfamily=plot_style['font_family'])
    ax.set_ylabel(ylabel, 
                  fontsize=plot_style['label_size'],
                  fontfamily=plot_style['font_family'])
    ax.set_title(f'{title_prefix}:\nLoad Efficiency vs. Array Size', 
                 fontsize=plot_style['title_size'], 
                 fontfamily=plot_style['font_family'])
    
    # Set x-axis ticks - format differently for custom values
    if custom_x_values is not None:
        ax.set_xticks(sorted_x_values)
        ax.set_xticklabels([f'{n:.1f}' for n in sorted_x_values])
    else:
        ax.set_xticks(sorted_x_values)
        ax.set_xticklabels([str(int(n)) for n in sorted_x_values])
    
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    # Create automatic legend - matplotlib will handle the scatter points with alpha
    ax.legend(fontsize=plot_style['legend_size'], loc='best',
             framealpha=0.9, ncol=2)
    
    plt.tight_layout()
    return fig, ax, baseline_value, sorted_x_values, sorted_means


def run_load_bearing_analysis(
    config_path: Path,
    verbose: bool = False,
    include_breakage: bool = True
) -> dict:
    """
    Run load-bearing capacity analysis.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    verbose : bool
        Print progress messages
    include_breakage : bool, default=True
        If True, includes both Breakage and Cycle tests
        If False, includes only Cycle tests
        
    Returns
    -------
    results : dict
        Dictionary containing analysis results and plot paths
    """
    if verbose:
        print("\n" + "="*70)
        test_mode = "BREAKAGE + CYCLE" if include_breakage else "CYCLE ONLY"
        print(f"LOAD-BEARING ANALYSIS ({test_mode})")
        print("="*70)
    
    # Resolve config path
    if config_path.is_dir():
        config_file = config_path / 'analysis_config.json'
    else:
        config_file = config_path
    
    # Load configuration
    config = load_json(config_file)
    
    # Get paths
    sample_metadata_path = Path(config['sample_metadata_path'])
    data_folder = Path(config['data_folder'])
    
    # Get sample types
    sample_types = GetSampleTypes(config_file)
    if not sample_types:
        print("❌ Error: No sample types found in config")
        return {'status': 'error', 'message': 'No sample types found'}
    
    if verbose:
        print(f"Sample types: {sample_types}")
        print(f"Total samples: {len(sample_types)}")
    
    # Create output directories
    output_paths = get_analysis_output_folder(config_file, 'stiffness', 'load_bearing')
    
    # Create subdirectories based on include_breakage flag
    mode_suffix = 'combined' if include_breakage else 'cycle_only'
    output_folder = output_paths['analysis'] / mode_suffix
    plots_folder = output_paths['plots'] / mode_suffix
    
    output_folder.mkdir(parents=True, exist_ok=True)
    plots_folder.mkdir(parents=True, exist_ok=True)
    
    # Get plot style
    plot_style = get_plot_style(config_file)
    plot_format = plot_style.get('format', 'png')
    plot_dpi = plot_style.get('dpi', 300)
    
    if verbose:
        print(f"\n{'='*70}")
        print("COLLECTING LOAD DATA")
        print(f"{'='*70}")
    
    # Collect data for each sample type
    mean_loads = []
    std_loads = []
    all_sample_loads = {}
    mean_loads_total = []  # Total load (not normalized)
    std_loads_total = []  # Total load std
    all_sample_loads_total = {}  # Total load per sample
    braided_sample_types = []  # Only keep braided samples
    equivalent_areas = []
    
    for sample_type in sample_types:
        if verbose:
            print(f"\n  Processing: {sample_type}")
        
        # Get sample metadata
        metadata = GetSampleMetadata(sample_type, sample_metadata_path)
        fabrication_type = metadata.get('fabrication_type', '')
        
        # Only process braided samples
        if fabrication_type != 'braided':
            if verbose:
                print(f"    ⚠ Skipping non-braided sample (fabrication_type: {fabrication_type})")
            continue
        
        total_unit_cells = metadata.get('total_unit_cells', None)
        if total_unit_cells is None or total_unit_cells <= 0:
            if verbose:
                print(f"    ⚠ No unit cell data, skipping")
            continue
        
        # Calculate per unit cell load (normalized)
        mean_load, std_load, loads = calculate_max_load(
            data_folder, sample_type, total_unit_cells, 
            normalize_per_cell=True, include_breakage=include_breakage
        )
        
        # Calculate total max load (not normalized)
        mean_load_total, std_load_total, loads_total = calculate_max_load(
            data_folder, sample_type, total_unit_cells,
            normalize_per_cell=False, include_breakage=include_breakage
        )

        equivalent_area = metadata.get('equivalent_area', None)
        
        # Only add if we have valid data
        braided_sample_types.append(sample_type)
        equivalent_areas.append(equivalent_area)
        mean_loads.append(mean_load)
        std_loads.append(std_load)
        all_sample_loads[sample_type] = loads
        mean_loads_total.append(mean_load_total)
        std_loads_total.append(std_load_total)
        all_sample_loads_total[sample_type] = loads_total
        
        if verbose:
            print(f"    Total unit cells: {total_unit_cells}")
            print(f"    Number of tests: {len(loads)}")
            print(f"    Mean load/cell: {mean_load:.4f} N")
            print(f"    Std load/cell: {std_load:.4f} N")
            print(f"    Mean total load: {mean_load_total:.4f} N")
            print(f"    Std total load: {std_load_total:.4f} N")
    
    # Check if we have any braided samples
    if len(braided_sample_types) == 0:
        if verbose:
            print("\n❌ No braided samples found with valid data")
        return {
            'status': 'error',
            'message': 'No braided samples found with valid data',
            'mean_loads': {},
            'std_loads': {},
            'plot_paths': []
        }
    
    # Convert to arrays
    mean_loads = np.array(mean_loads)
    std_loads = np.array(std_loads)
    mean_loads_total = np.array(mean_loads_total)
    std_loads_total = np.array(std_loads_total)
    
    # Get sample colors for braided samples only
    sample_colors = [GetSampleTypeRepresentativeColor(sample_metadata_path, st) for st in braided_sample_types]
    
    if verbose:
        print(f"\n{'='*70}")
        print("CREATING PLOTS")
        print(f"{'='*70}")
        print(f"Plotting {len(braided_sample_types)} braided samples")
    
    # Create statistical plots
    figures = create_statistical_plots(
        sample_types=braided_sample_types,
        values=mean_loads,
        std_values=std_loads,
        colors=sample_colors,
        ylabel='Load per Unit Cell (N)',
        title_prefix='Load-Bearing Capacity up to 20% Strain',
        value_format='.3f',
        figsize=(10, 6),
        plot_style=plot_style,
        orientation='vertical'
    )
    
    # Save figures
    plot_paths = []
    for plot_type, fig in figures.items():
        filename = f'load_bearing_{plot_type}'
        save_figure(fig, plots_folder, filename, dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'{filename}.{plot_format}'))
        if verbose:
            print(f"  ✓ Saved {filename}.{plot_format}")
    
    # Create Cooperative Strengthening Trend plot
    if verbose:
        print(f"\n  Creating Cooperative Strengthening Trend plot...")
    
    coop_fig = _create_cooperative_strengthening_plot(
        braided_sample_types,
        mean_loads,
        std_loads,
        all_sample_loads,
        sample_colors,
        sample_metadata_path,
        plot_style
    )

    if coop_fig is not None:
        fig, ax, baseline_value, sorted_cells, sorted_means = coop_fig
        # Add horizontal baseline
        ax.axhline(y=baseline_value, color='red', linestyle='--', linewidth=2, 
                   zorder=1, alpha=0.4, label='Single Cell Baseline')
        # Fill gain zone
        ax.fill_between(sorted_cells, baseline_value, sorted_means, 
                         where=(sorted_means >= baseline_value),
                         color='#A8D5BA', alpha=0.3, interpolate=True, zorder=2)
        coop_fig = fig
    
    if coop_fig is not None:
        filename = 'load_bearing_cooperative_trend'
        save_figure(coop_fig, plots_folder, filename, dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'{filename}.{plot_format}'))
        if verbose:
            print(f"  ✓ Saved {filename}.{plot_format}")
    
    # Create Normalized Cooperative Gain Factor plot
    if verbose:
        print(f"\n  Creating Normalized Cooperative Gain Factor plot...")
    
    # Initialize cooperative gain factors
    cooperative_gain_factors = {}
    
    # Find baseline load for normalization (single unit cell W6_100)
    baseline_load = None
    for sample_type in braided_sample_types:
        metadata = GetSampleMetadata(sample_type, sample_metadata_path)
        if metadata.get('total_unit_cells', None) == 1:
            idx = braided_sample_types.index(sample_type)
            baseline_load = mean_loads[idx]
            break
    
    if baseline_load is not None and baseline_load > 0:
        # Normalize mean loads and stds
        normalized_means = mean_loads / baseline_load
        normalized_stds = std_loads / baseline_load
        
        # Calculate cooperative gain factors (normalized means) for each sample type
        cooperative_gain_factors = {}
        for idx, sample_type in enumerate(braided_sample_types):
            cooperative_gain_factors[sample_type] = float(normalized_means[idx])
        
        # Normalize individual loads
        normalized_sample_loads = {}
        for sample_type, loads in all_sample_loads.items():
            normalized_sample_loads[sample_type] = [load / baseline_load for load in loads]
        
        norm_coop_fig = _create_cooperative_strengthening_plot(
            braided_sample_types,
            normalized_means,
            normalized_stds,
            normalized_sample_loads,
            sample_colors,
            sample_metadata_path,
            plot_style,
            ylabel='Cooperative Gain Factor (G)',
            title_prefix='Cooperative Gain Factor Trend'
        )
        
        if norm_coop_fig is not None:
            fig, ax, baseline_value, sorted_cells, sorted_means = norm_coop_fig
            # Add horizontal baseline at 1.0 (normalized)
            ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, 
                       zorder=1, alpha=0.4, label='Single Cell Baseline')
            # Fill gain zone
            ax.fill_between(sorted_cells, 1.0, sorted_means, 
                             where=(sorted_means >= 1.0),
                             color='#A8D5BA', alpha=0.3, interpolate=True, zorder=2)
            norm_coop_fig = fig
            
            filename = 'load_bearing_normalized_cooperative_trend'
            save_figure(norm_coop_fig, plots_folder, filename, dpi=plot_dpi, format=plot_format)
            plot_paths.append(str(plots_folder / f'{filename}.{plot_format}'))
            if verbose:
                print(f"  ✓ Saved {filename}.{plot_format}")
    else:
        if verbose:
            print(f"  ⚠ Skipping normalized plot - no valid baseline found")
    
    # ========================================================================
    # Create plots for TOTAL MAX LOAD (not normalized per unit cell)
    # ========================================================================
    if verbose:
        print(f"\n{'='*70}")
        print("CREATING TOTAL MAX LOAD PLOTS (NOT NORMALIZED)")
        print(f"{'='*70}")
    
    # Create statistical plots for total load
    figures_total = create_statistical_plots(
        sample_types=braided_sample_types,
        values=mean_loads_total,
        std_values=std_loads_total,
        colors=sample_colors,
        ylabel='Total Maximum Load (N)',
        title_prefix='Total Load-Bearing Capacity up to 20% Strain',
        value_format='.3f',
        figsize=(10, 6),
        plot_style=plot_style,
        orientation='vertical'
    )
    
    # Save total load figures
    for plot_type, fig in figures_total.items():
        filename = f'load_bearing_total_{plot_type}'
        save_figure(fig, plots_folder, filename, dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'{filename}.{plot_format}'))
        if verbose:
            print(f"  ✓ Saved {filename}.{plot_format}")
    
    # Import scipy for power law fitting (used in cooperative plots)
    from scipy.optimize import curve_fit
    
    # Define power law function for scaling analysis
    def power_law(x, alpha):
        return x ** alpha
    
    # Create Cooperative Strengthening Trend plot for TOTAL LOAD
    if verbose:
        print(f"\n  Creating Total Load Cooperative Strengthening Trend plot...")
    
    coop_fig_total = _create_cooperative_strengthening_plot(
        braided_sample_types,
        mean_loads_total,
        std_loads_total,
        all_sample_loads_total,
        sample_colors,
        sample_metadata_path,
        plot_style,
        ylabel='Total Maximum Load (N)',
        title_prefix='Total Load Cooperative Strengthening Trend',
        custom_x_values=np.array(equivalent_areas) / equivalent_areas[0],
        xlabel='Equivalent Area (normalized to single cell)'
    )

    if coop_fig_total is not None:
        fig, ax, baseline_value, sorted_cells, sorted_means = coop_fig_total
        # Add linear baseline (total load: y = x * single_cell_load)
        baseline_x = sorted_cells
        baseline_y = sorted_cells * baseline_value
        ax.plot(baseline_x, baseline_y, color='red', linestyle='--', linewidth=2, 
                zorder=1, alpha=0.4, label='Linear Scaling Expectation')
        # Fill gain zone (above baseline - cooperative strengthening)
        ax.fill_between(sorted_cells, baseline_y, sorted_means, 
                         where=(sorted_means >= baseline_y),
                         color='#A8D5BA', alpha=0.3, interpolate=True, zorder=2)
        # Fill loss zone (below baseline - weaker than expected)
        ax.fill_between(sorted_cells, 0, baseline_y,
                         color='#E8E8A8', alpha=0.3, interpolate=True, zorder=2)
        
        # Calculate Power Law Exponent (alpha) for super-linear scaling
        x_fit = np.array(sorted_cells)
        y_fit = np.array(sorted_means) / baseline_value  # Normalize to single cell
        
        # Fit power law to normalized data
        popt, _ = curve_fit(power_law, x_fit, y_fit)
        alpha = popt[0]
        
        # Add fitted curve to plot (denormalized back to total load)
        x_smooth = np.linspace(min(x_fit), max(x_fit), 100)
        y_smooth = (x_smooth ** alpha) * baseline_value
        ax.plot(x_smooth, y_smooth, color='blue', linestyle=':', linewidth=2, 
                zorder=3, alpha=0.7, label=f'Power Law Fit ($N^{{{alpha:.2f}}}$)')
        
        # Add annotation with alpha value
        annotation_text = (f"Super-Linear Scaling\n"
                           f"$\\alpha = {alpha:.2f}$ ($F \\propto N^{{{alpha:.2f}}}$)")
        ax.text(0.05, 0.95, annotation_text, transform=ax.transAxes, 
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        # Update legend to include the fitted curve
        ax.legend(fontsize=plot_style['legend_size'], loc='best',
                 framealpha=0.9, ncol=2)
        
        coop_fig_total = fig
    
    if coop_fig_total is not None:
        filename = 'load_bearing_total_cooperative_trend'
        save_figure(coop_fig_total, plots_folder, filename, dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'{filename}.{plot_format}'))
        if verbose:
            print(f"  ✓ Saved {filename}.{plot_format}")
    
    # Create Normalized Total Load Cooperative Strengthening Trend plot
    if verbose:
        print(f"\n  Creating Normalized Total Load Cooperative Strengthening Trend plot...")
    
    # Find baseline total load for normalization (single unit cell W6_100)
    baseline_total_load = None
    for sample_type in braided_sample_types:
        metadata = GetSampleMetadata(sample_type, sample_metadata_path)
        if metadata.get('total_unit_cells', None) == 1:
            idx = braided_sample_types.index(sample_type)
            baseline_total_load = mean_loads_total[idx]
            break
    
    if baseline_total_load is not None and baseline_total_load > 0:
        # Normalize total load means and stds
        normalized_means_total = mean_loads_total / baseline_total_load
        normalized_stds_total = std_loads_total / baseline_total_load
        
        # Normalize individual total loads
        normalized_sample_loads_total = {}
        for sample_type, loads in all_sample_loads_total.items():
            normalized_sample_loads_total[sample_type] = [load / baseline_total_load for load in loads]
        
        norm_coop_fig_total = _create_cooperative_strengthening_plot(
            braided_sample_types,
            normalized_means_total,
            normalized_stds_total,
            normalized_sample_loads_total,
            sample_colors,
            sample_metadata_path,
            plot_style,
            ylabel='Normalized Total Maximum Load (relative to single cell)',
            title_prefix='Normalized Total Load Cooperative Strengthening Trend',
            custom_x_values=np.array(equivalent_areas) / equivalent_areas[0],
            xlabel='Equivalent Area (normalized to single cell)'
        )

        if norm_coop_fig_total is not None:
            fig, ax, baseline_value, sorted_cells, sorted_means = norm_coop_fig_total
            # Add linear baseline (normalized: y = x)
            baseline_x = sorted_cells
            baseline_y = sorted_cells  # y = x for normalized
            ax.plot(baseline_x, baseline_y, color='red', linestyle='--', linewidth=2, 
                    zorder=1, alpha=0.4, label='Linear Scaling Expectation')
            # Fill gain zone (above baseline - cooperative strengthening)
            ax.fill_between(sorted_cells, baseline_y, sorted_means, 
                             where=(sorted_means >= baseline_y),
                             color='#A8D5BA', alpha=0.3, interpolate=True, zorder=2)
            # Fill loss zone (below baseline - weaker than expected)
            ax.fill_between(sorted_cells, 0, baseline_y,
                             color='#E8E8A8', alpha=0.3, interpolate=True, zorder=2)
            
            # Calculate Power Law Exponent (alpha) for super-linear scaling
            x_fit = np.array(sorted_cells)
            y_fit = np.array(sorted_means)  # Already normalized
            
            # Fit power law to normalized data
            popt, _ = curve_fit(power_law, x_fit, y_fit)
            alpha = popt[0]
            
            # Add fitted curve to plot
            x_smooth = np.linspace(min(x_fit), max(x_fit), 100)
            y_smooth = x_smooth ** alpha
            ax.plot(x_smooth, y_smooth, color='blue', linestyle=':', linewidth=2, 
                    zorder=3, alpha=0.7, label=f'Power Law Fit ($N^{{{alpha:.2f}}}$)')
            
            # Add annotation with alpha value
            annotation_text = (f"Super-Linear Scaling\n"
                               f"$\\alpha = {alpha:.2f}$ ($F \\propto N^{{{alpha:.2f}}}$)")
            ax.text(0.05, 0.95, annotation_text, transform=ax.transAxes, 
                    fontsize=12, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
            
            # Update legend to include the fitted curve
            ax.legend(fontsize=plot_style['legend_size'], loc='best',
                     framealpha=0.9, ncol=2)
            
            norm_coop_fig_total = fig
            
            filename = 'load_bearing_total_normalized_cooperative_trend'
            save_figure(norm_coop_fig_total, plots_folder, filename, dpi=plot_dpi, format=plot_format)
            plot_paths.append(str(plots_folder / f'{filename}.{plot_format}'))
            if verbose:
                print(f"  ✓ Saved {filename}.{plot_format}")
    else:
        if verbose:
            print(f"  ⚠ Skipping normalized total load plot - no valid baseline found")
    
    # Save results
    results = {
        'sample_types': braided_sample_types,
        'mean_loads_per_cell': mean_loads.tolist(),
        'std_loads_per_cell': std_loads.tolist(),
        'all_loads': {k: v for k, v in all_sample_loads.items()},
        'mean_loads_total': mean_loads_total.tolist(),
        'std_loads_total': std_loads_total.tolist(),
        'all_loads_total': {k: v for k, v in all_sample_loads_total.items()},
        'cooperative_gain_factors': cooperative_gain_factors,
        'fit_power_law': {'alpha': alpha},
        'plots': plot_paths,
        'test_mode': 'combined' if include_breakage else 'cycle_only',
        'includes_breakage': include_breakage
    }
    
    # Save results using centralized utility
    results_path = save_analysis_results(
        results_dict=results,
        output_folder=output_folder,
        filename=f'load_bearing_results_{mode_suffix}.json',
        backup=False,
        verbose=verbose
    )
    
    # Save cooperative gain factors to sample_metadata.json
    if cooperative_gain_factors:
        AddSampleMetadataProperty(
            sample_metadata_path,
            'cooperative_gain_factor',
            cooperative_gain_factors,
            overwrite=True
        )
        if verbose:
            print(f"\n✓ Cooperative gain factors saved to sample_metadata.json")
            print(f"  Property: 'cooperative_gain_factor'")
            print(f"  Samples: {list(cooperative_gain_factors.keys())}")
    
    if verbose:
        print(f"\n✓ Load-bearing analysis complete")
        print(f"  Results saved to: {results_path}")
        print(f"  Plots saved to: {plots_folder}")
    
    return results


# ============================================================================
# Standalone execution
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run load-bearing analysis',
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
    config_path = Path(args.config)
    
    # Run analysis
    results = run_load_bearing_analysis(config_path, verbose=args.verbose or True)
    
    if args.verbose:
        print(f"\n✓ Load-bearing analysis complete")
        print(f"  Analyzed {len(results.get('sample_types', []))} sample types")
