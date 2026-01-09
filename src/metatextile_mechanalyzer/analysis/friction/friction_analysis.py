"""
Friction and Damping Analysis

This module analyzes friction-related behavior in textile materials including:
- Specific Damping Capacity (SDC) from hysteresis loops
- Energy dissipation per cycle
- Friction coefficient evolution
- Cyclic degradation of damping properties

The analysis uses Cycle and MultiCycles test data to extract friction metrics.

Metrics extracted and saved to sample_metadata.json under 'friction_features':
- sdc_mean: Mean specific damping capacity across cycles (%)
- sdc_std: Standard deviation of SDC
- sdc_per_cycle: Array of SDC values for each cycle
- dissipation_energy_mean: Mean energy dissipated per cycle (J or kJ/kg)
- dissipation_energy_std: Standard deviation
- friction_coefficient_mean: Effective friction coefficient
- damping_degradation_rate: Rate of SDC decrease per cycle (%/cycle)

Usage:
    from metatextile_mechanalyzer.analysis.friction.friction_analysis import run_friction_analysis
    
    # Run analysis
    results = run_friction_analysis(
        config_path='configs/case-1',
        verbose=True
    )
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import json

from metatextile_mechanalyzer.core.json_utils import load_json, save_analysis_results
from metatextile_mechanalyzer.core.sample_metadata import (
    GetSampleMetadata,
    AddSampleMetadataProperty,
    GetSampleTypeRepresentativeColor,
)
from metatextile_mechanalyzer.analysis.utils.config_utils import (
    GetSampleTypes,
    get_plot_style
)
from metatextile_mechanalyzer.analysis.utils.output_utils import (
    get_analysis_output_folder,
    save_figure
)
from metatextile_mechanalyzer.analysis.utils.plot_utils import (
    create_comparative_XY_plot,
    create_statistical_plots,
    combined_normalized_bar_plot_with_reference
)


def _create_bar_and_scatter_with_line(
    sample_types: List[str],
    y_values: np.ndarray,
    x_values: np.ndarray,
    sample_colors: List[str],
    y_label: str,
    x_label: str,
    title_prefix: str,
    filename_prefix: str,
    plots_folder: Path,
    plot_style: Dict,
    plot_bar: bool = True,
    plot_scatter: bool = True,
    verbose: bool = False
):
    """
    Helper function to create bar plot and scatter plot with connecting line.
    
    This encapsulates the repeated pattern of:
    1. Bar plot: y_values vs sample_type (optional)
    2. Scatter plot: y_values vs x_values with grey dashed line connecting sorted points (optional)
    
    Parameters
    ----------
    sample_types : List[str]
        List of sample type names
    y_values : np.ndarray
        Y-axis values for each sample type
    x_values : np.ndarray
        X-axis values for each sample type
    sample_colors : List[str]
        Colors for each sample type
    y_label : str
        Label for Y-axis
    x_label : str
        Label for X-axis
    title_prefix : str
        Prefix for plot titles
    filename_prefix : str
        Prefix for saved filenames
    plots_folder : Path
        Folder to save plots
    plot_style : Dict
        Plot style configuration
    plot_bar : bool, optional
        Whether to create bar plot, by default True
    plot_scatter : bool, optional
        Whether to create scatter plot with line, by default True
    verbose : bool, optional
        Print progress messages, by default False
    """
    if verbose:
        plot_types = []
        if plot_bar:
            plot_types.append("bar")
        if plot_scatter:
            plot_types.append("scatter")
        print(f"  Creating {title_prefix} plots: {', '.join(plot_types)}...")
    
    # 1. Bar plot (optional)
    if plot_bar:
        figs_bar = create_statistical_plots(
            sample_types=sample_types,
            values=y_values,
            std_values=None,
            colors=sample_colors,
            ylabel=y_label,
            title_prefix=title_prefix,
            plot_style=plot_style
        )
        
        if 'bar' in figs_bar:
            save_figure(figs_bar['bar'], plots_folder, f'{filename_prefix}_bar', 
                       plot_style['dpi'], plot_style['format'])
            plt.close(figs_bar['bar'])
    
    # 2. Scatter plot with line (optional)
    if plot_scatter:
        x_data_dict = {st: [x] for st, x in zip(sample_types, x_values)}
        y_data_dict = {st: [y] for st, y in zip(sample_types, y_values)}
        color_dict = {st: c for st, c in zip(sample_types, sample_colors)}
        
        fig_scatter = create_comparative_XY_plot(
            trajectory_data={s: {} for s in sample_types},
            sample_colors=color_dict,
            plot_style=plot_style,
            x_data_func=x_data_dict,
            y_data_func=y_data_dict,
            x_label=x_label,
            y_label=y_label,
            title=f'{title_prefix} vs {x_label}',
            connect_points=False,
            markers={st: 'o' for st in sample_types}
        )
        
        # Add grey discontinuous line joining all points
        ax = fig_scatter.gca()
        sorted_indices = np.argsort(x_values)
        ax.plot(x_values[sorted_indices], y_values[sorted_indices], 
               '--', color='grey', linewidth=2, alpha=0.6, zorder=1)
        
        save_figure(fig_scatter, plots_folder, f'{filename_prefix}_scatter', 
                   plot_style['dpi'], plot_style['format'])
        plt.close(fig_scatter)


def _create_first_last_cycle_plot(
    sample_types: List[str],
    y_first: List,
    y_last: List,
    x_values: np.ndarray,
    sample_colors: List[str],
    y_label: str,
    x_label: str,
    title: str,
    filename: str,
    plots_folder: Path,
    plot_style: Dict,
    verbose: bool = False
):
    """
    Helper function to create scatter plot with first and last cycle data.
    
    First cycle uses square markers, last cycle uses circle markers.
    All first cycle points are connected with a line, and all last cycle points 
    are connected with another line.
    """
    if verbose:
        print(f"  Creating {title}...")
    
    # Create figure
    fig, ax = plt.subplots(figsize=plot_style.get('figsize', (10, 6)))
    
    # Plot first cycle data
    ax.scatter(x_values, y_first, c=sample_colors, marker='s', 
              s=100, label='First Cycle', edgecolors='black', linewidths=1, zorder=3)
    ax.plot(x_values, y_first, color='gray', linestyle='--', 
           linewidth=1.5, alpha=0.6, zorder=2)
    
    # Plot last cycle data
    ax.scatter(x_values, y_last, c=sample_colors, marker='o', 
              s=100, label='Last Cycle', edgecolors='black', linewidths=1, zorder=3)
    ax.plot(x_values, y_last, color='gray', linestyle='--', 
           linewidth=1.5, alpha=0.6, zorder=2)
    
    # Set labels and title
    ax.set_xlabel(x_label, fontsize=plot_style.get('label_size', 12), fontfamily=plot_style.get('font_family', 'Helvetica'))
    ax.set_ylabel(y_label, fontsize=plot_style.get('label_size', 12), fontfamily=plot_style.get('font_family', 'Helvetica'))
    ax.set_title(title, fontsize=plot_style.get('title_size', 14), fontfamily=plot_style.get('font_family', 'Helvetica'))
    ax.legend(fontsize=plot_style.get('legend_size', 10))
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_figure(fig, plots_folder, filename, 
               plot_style['dpi'], plot_style['format'])
    plt.close(fig)

def get_textile_cross_sections(
    sample_type: str,
    sample_metadata: Dict
) -> Tuple[Optional[float], Optional[float]]:
    """
    Retrieve textile cross-sectional area and density from config.
    
    Parameters
    ----------
    sample_type : str
        Sample type name
    sample_metadata : Dict
        Sample metadata dictionary for the specific sample type
        
    Returns
    -------
    area : Optional[float]
        Cross-sectional area in mm² (None if not found)
    density : Optional[float]
        Density in g/mm³ (None if not found)
    """
    volume = sample_metadata.get('volume', None)
    cells_x = sample_metadata.get('unit_cells_x', None)
    cells_y = sample_metadata.get('unit_cells_y', None)
    fibers = sample_metadata.get('num_fibers', None)
    if volume is None or cells_x is None or cells_y is None or fibers is None:
        raise ValueError(f"Insufficient data to compute fiber cross sections params for {sample_type}")
    
    cs = (cells_x * cells_y*fibers**2)+(2*cells_x*cells_y-cells_x-cells_y)*4*fibers
    cs_density = cs / volume
    
    return cs, cs_density


def get_friction_metrics_per_sample_type(
    sample_metadata: Dict
) -> Dict[str, Dict]:
    
    modulus_features = sample_metadata.get('modulus_features', None)
    stiffness_contrast_ratio = sample_metadata.get('stiffness_contrast_ratio', None) if modulus_features else None
    cooperative_gain_factor = sample_metadata.get('cooperative_gain_factor', None) if modulus_features else None

    modulus_features = sample_metadata.get('modulus_features', None)
    yield_stress = modulus_features.get('yield_stress', None) if modulus_features else None
    plateau_modulus = modulus_features.get('plateau_modulus', None) if modulus_features else None

    multicycle_features = sample_metadata.get('multicycle_analysis_results', None)
    SEA_dissipation_per_cycle = multicycle_features.get('SEA_dissipation_per_cycle', None) if multicycle_features else None
    ED_dissipation_per_cycle = multicycle_features.get('ED_dissipation_per_cycle', None) if multicycle_features else None
    sdc_per_cycle = multicycle_features.get('sdc_per_cycle', None) if multicycle_features else None
    #sdc_per_cycle_std = multicycle_features.get('sdc_per_cycle_std', None) if multicycle_features else None
    
    return {
        'stiffness_contrast_ratio': stiffness_contrast_ratio,
        'cooperative_gain_factor': cooperative_gain_factor,
        'yield_stress': yield_stress,
        'plateau_modulus': plateau_modulus,
        'SEA_dissipation_per_cycle': SEA_dissipation_per_cycle,
        'ED_dissipation_per_cycle': ED_dissipation_per_cycle,
        'sdc_per_cycle': sdc_per_cycle
    }



def run_friction_analysis(
    config_path: Path,
    verbose: bool = False
) -> Dict:
    """
    Main orchestrator for friction and damping analysis.
    
    Analyzes Cycle and MultiCycles tests to extract friction-related metrics.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    verbose : bool
        Print progress messages for debugging
        
    Returns
    -------
    results : Dict
        All friction analysis results
    """
    if verbose:
        print("\n" + "=" * 70)
        print("FRICTION ANALYSIS - Starting")
        print("=" * 70)
    
    # Resolve config path
    if isinstance(config_path, str):
        config_path = Path(config_path)
    
    if verbose:
        print(f"\nConfiguration path: {config_path}")
    
    if config_path.is_dir():
        config_file = config_path / 'analysis_config.json'
    else:
        config_file = config_path
    
    if verbose:
        print(f"Config file: {config_file}")
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    # Load config
    if verbose:
        print("\nLoading configuration...")
    
    config = load_json(config_file)
    sample_metadata_path = Path(config['sample_metadata_path'])
    
    if verbose:
        print(f"Sample metadata path: {sample_metadata_path}")
    
    # Get sample types
    if verbose:
        print("\nGetting sample types...")
    
    # Load all metadata to filter by fabrication type
    all_metadata = load_json(sample_metadata_path)
    samples_dict = all_metadata.get('samples', {})
    
    sample_types = GetSampleTypes(config_file)
    sample_types = [st for st in sample_types if samples_dict.get(st, {}).get('fabrication_type', None) == "braided"]
    
    if verbose:
        print(f"Found {len(sample_types)} braided sample types")
        print(f"Sample types: {sample_types}")
    
    # Check which samples have multicycle data
    multicycle_sample_types = [st for st in sample_types if samples_dict.get(st, {}).get('multicycle_analysis_results', None) is not None]
    
    if verbose:
        print(f"Found {len(multicycle_sample_types)} braided sample types with multicycle data")
        if multicycle_sample_types:
            print(f"Multicycle sample types: {multicycle_sample_types}")
    
    # ========================================================================
    # Process each sample type
    # ========================================================================
    
    if verbose:
        print("\n" + "=" * 70)
        print("PROCESSING SAMPLES")
        print("=" * 70)

    results = {
        'stiffness_contrast_ratio': [],
        'cooperative_gain_factor': [],
        'yield_stress': [],
        'plateau_modulus': [],
        'SEA_dissipation_firstCycle': [],
        'SEA_dissipation_lastCycle': [],
        'ED_dissipation_firstCycle': [],
        'ED_dissipation_lastCycle': [],
        'sdc_firstCycle': [],
        'sdc_lastCycle': [],
        'cs': [],
        'cs_density': [],
        'total_unit_cells': []
    }
    
    for i, sample_type in enumerate(sample_types):
        sample_metadata = GetSampleMetadata(sample_type,sample_metadata_path)
        if verbose:
            print(f"\n[{i+1}/{len(sample_types)}] Processing: {sample_type}")
        
        try:
            if verbose:
                print(f"  Getting textile cross sections...")
            
            cs, cs_density = get_textile_cross_sections(
                sample_type,
                sample_metadata
            )
            
            if verbose:
                print(f"    cs = {cs}")
                print(f"    cs_density = {cs_density:.6f}")
            
            if verbose:
                print(f"  Getting friction metrics...")
            
            result = get_friction_metrics_per_sample_type(
                sample_metadata
            )
            
            if verbose:
                print(f"    stiffness_contrast_ratio = {result['stiffness_contrast_ratio']}")
                print(f"    cooperative_gain_factor = {result['cooperative_gain_factor']}")
                print(f"    yield_stress = {result['yield_stress']}")
                print(f"    plateau_modulus = {result['plateau_modulus']}")
            
            total_unit_cells = sample_metadata.get('total_unit_cells', None)
            
            if verbose:
                print(f"    total_unit_cells = {total_unit_cells}")
            
            results['stiffness_contrast_ratio'].append(result['stiffness_contrast_ratio'])
            results['cooperative_gain_factor'].append(result['cooperative_gain_factor'])
            results['yield_stress'].append(result['yield_stress'])
            results['plateau_modulus'].append(result['plateau_modulus'])
            
            # Extract cycle data
            if verbose:
                print(f"  Extracting cycle data...")
            
            SEA_first = result['SEA_dissipation_per_cycle'][0] if result['SEA_dissipation_per_cycle'] else None
            SEA_last = result['SEA_dissipation_per_cycle'][-1] if result['SEA_dissipation_per_cycle'] else None
            ED_first = result['ED_dissipation_per_cycle'][0] if result['ED_dissipation_per_cycle'] else None
            ED_last = result['ED_dissipation_per_cycle'][-1] if result['ED_dissipation_per_cycle'] else None
            sdc_first = result['sdc_per_cycle'][0] if result['sdc_per_cycle'] else None
            sdc_last = result['sdc_per_cycle'][-1] if result['sdc_per_cycle'] else None
            
            if verbose:
                print(f"    SEA first/last = {SEA_first} / {SEA_last}")
                print(f"    ED first/last = {ED_first} / {ED_last}")
                print(f"    SDC first/last = {sdc_first} / {sdc_last}")
            
            results['SEA_dissipation_firstCycle'].append(SEA_first)
            results['SEA_dissipation_lastCycle'].append(SEA_last)
            results['ED_dissipation_firstCycle'].append(ED_first)
            results['ED_dissipation_lastCycle'].append(ED_last)
            results['sdc_firstCycle'].append(sdc_first)
            results['sdc_lastCycle'].append(sdc_last)
            results['cs'].append(cs)
            results['cs_density'].append(cs_density)
            results['total_unit_cells'].append(total_unit_cells)
            
            if verbose:
                print(f"  ✓ {sample_type} processed successfully")
                
        except Exception as e:
            if verbose:
                print(f"  ✗ Error processing {sample_type}: {e}")
                import traceback
                traceback.print_exc()
            raise ValueError(f"Friction analysis failed for {sample_type}: {e}")
    
    # Check if any samples were processed
    if not sample_types:
        if verbose:
            print("No braided samples found. Skipping friction analysis.")
        return {}
    
    # ========================================================================
    # Create output folders
    # ========================================================================

    # Create output folder
    output_paths = get_analysis_output_folder(config_file, 'friction','friction_analysis')
    
    if verbose:
        print(f"\nFriction Analysis")
    # Aggregate results
    if verbose:
        print("\nAggregating results...")
    
    # ========================================================================
    # Plotting
    # ========================================================================

    # Get plot configuration
    plot_style = get_plot_style(config_file)
    sample_colors = [GetSampleTypeRepresentativeColor(sample_metadata_path, st) for st in sample_types]
    
    # Convert lists to numpy arrays
    cs_array = np.array(results['cs'])
    cs_density_array = np.array(results['cs_density'])
    total_unit_cells_array = np.array(results['total_unit_cells'])
    cg_array = np.array(results['cooperative_gain_factor'])
    scr_array = np.array(results['stiffness_contrast_ratio'])
    ys_array = np.array(results['yield_stress'])
    pm_array = np.array(results['plateau_modulus'])
    
    # Create plots folder
    plots_folder = output_paths['plots']
    
    if verbose:
        print("\nGenerating plots...")
    
    # ========================================================================
    # Plots 1 & 2: Contact Sites and Contact Site Density
    # ========================================================================
    _create_bar_and_scatter_with_line(
        sample_types, cs_array, total_unit_cells_array, sample_colors,
        'Contact Sites (CS)', 'Total Unit Cells', 'Contact Sites',
        'cs_vs_sample_type', plots_folder, plot_style, verbose
    )
    
    _create_bar_and_scatter_with_line(
        sample_types, cs_density_array, total_unit_cells_array, sample_colors,
        'Contact Site Density (CS/mm³)', 'Total Unit Cells', 'Contact Site Density',
        'cs_density_vs_sample_type', plots_folder, plot_style, verbose
    )
    
    # ========================================================================
    # Plots 3 & 4: First/Last Cycle Comparisons
    # ========================================================================
    # Prepare data for first/last cycle plots
    if multicycle_sample_types:
        # Use actual first and last cycle data for samples that have it
        sea_first_data = []
        sea_last_data = []
        sdc_first_data = []
        sdc_last_data = []
        plot_sample_types = []
        plot_colors = []
        plot_cs_density = []
        
        for i, sample_type in enumerate(sample_types):
            if sample_type in multicycle_sample_types:
                # Use actual multicycle data
                multicycle_idx = multicycle_sample_types.index(sample_type)
                sea_first_data.append(results['SEA_dissipation_firstCycle'][multicycle_idx])
                sea_last_data.append(results['SEA_dissipation_lastCycle'][multicycle_idx])
                sdc_first_data.append(results['sdc_firstCycle'][multicycle_idx])
                sdc_last_data.append(results['sdc_lastCycle'][multicycle_idx])
            else:
                # Use first cycle data for both (since no multicycle data)
                sea_first_data.append(results['SEA_dissipation_firstCycle'][i] if results['SEA_dissipation_firstCycle'][i] is not None else 0)
                sea_last_data.append(results['SEA_dissipation_firstCycle'][i] if results['SEA_dissipation_firstCycle'][i] is not None else 0)
                sdc_first_data.append(results['sdc_firstCycle'][i] if results['sdc_firstCycle'][i] is not None else 0)
                sdc_last_data.append(results['sdc_firstCycle'][i] if results['sdc_firstCycle'][i] is not None else 0)
            
            plot_sample_types.append(sample_type)
            plot_colors.append(sample_colors[i])
            plot_cs_density.append(cs_density_array[i])
        
        plot_title_suffix = ""
    else:
        # No multicycle data available - use first cycle data for all (or 0 if None)
        sea_first_data = [x if x is not None else 0 for x in results['SEA_dissipation_firstCycle']]
        sea_last_data = [x if x is not None else 0 for x in results['SEA_dissipation_firstCycle']]  # Same as first
        sdc_first_data = [x if x is not None else 0 for x in results['sdc_firstCycle']]
        sdc_last_data = [x if x is not None else 0 for x in results['sdc_firstCycle']]  # Same as first
        plot_sample_types = sample_types
        plot_colors = sample_colors
        plot_cs_density = cs_density_array
        plot_title_suffix = " (First Cycle Only)"
    
    _create_first_last_cycle_plot(
        plot_sample_types, sea_first_data, sea_last_data,
        np.array(plot_cs_density), plot_colors,
        'SEA Dissipation (J/g)', 'Contact Site Density (cs/mm³)',
        f'SEA Dissipation vs Contact Site Density{plot_title_suffix}', 'SEA_dissipation_vs_cs_density',
        plots_folder, plot_style, verbose
    )
    
    _create_first_last_cycle_plot(
        plot_sample_types, sdc_first_data, sdc_last_data,
        np.array(plot_cs_density), plot_colors,
        'Specific Damping Capacity (%)', 'Contact Site Density (cs/mm³)',
        f'SDC vs Contact Site Density{plot_title_suffix}', 'sdc_vs_cs_density',
        plots_folder, plot_style, verbose
    )
    
    # ========================================================================
    # Plots 5 & 6: Cooperative Gain and Stiffness Contrast
    # ========================================================================
    _create_bar_and_scatter_with_line(
        sample_types, cg_array, cs_array, sample_colors,
        'Cooperative Gain Factor', 'Contact Sites (cs)', 'Cooperative Gain Factor',
        'cooperative_gain_vs_cs', plots_folder, plot_style, plot_bar=False, verbose=verbose
    )
    
    _create_bar_and_scatter_with_line(
        sample_types, scr_array, cs_density_array, sample_colors,
        'Stiffness Contrast Ratio', 'Contact Site Density (cs/mm³)', 'Stiffness Contrast Ratio',
        'stiffness_contrast_vs_cs_density', plots_folder, plot_style, plot_bar=False, verbose=verbose
    )
    
    # ========================================================================
    # Plot 7: Frictional Synergy (ψ) = ED_dissipation/cs
    # ========================================================================
    if verbose:
        print("  Creating Frictional Synergy (ψ) plots...")
    
    # Prepare ψ data for all samples
    if multicycle_sample_types:
        # Use actual first and last cycle data for samples that have it
        psi_first_data = []
        psi_last_data = []
        psi_plot_sample_types = []
        psi_plot_colors = []
        psi_plot_unit_cells = []
        
        for i, sample_type in enumerate(sample_types):
            if sample_type in multicycle_sample_types:
                # Use actual multicycle data - calculate psi from ED dissipation
                multicycle_idx = multicycle_sample_types.index(sample_type)
                ed_first = results['ED_dissipation_firstCycle'][multicycle_idx]
                ed_last = results['ED_dissipation_lastCycle'][multicycle_idx]
                psi_first_data.append(ed_first / cs_array[i] if ed_first is not None else 0)
                psi_last_data.append(ed_last / cs_array[i] if ed_last is not None else 0)
            else:
                # Use first cycle data for both (since no multicycle data)
                psi_val = results['ED_dissipation_firstCycle'][i] / cs_array[i] if results['ED_dissipation_firstCycle'][i] is not None else 0
                psi_first_data.append(psi_val)
                psi_last_data.append(psi_val)  # Same as first
            
            psi_plot_sample_types.append(sample_type)
            psi_plot_colors.append(sample_colors[i])
            psi_plot_unit_cells.append(total_unit_cells_array[i])
        
        psi_title_suffix = ""
        # Store psi values for all samples
        results['psi_firstCycle'] = psi_first_data
        results['psi_lastCycle'] = psi_last_data
    else:
        # No multicycle data available - calculate ψ using first cycle data (or 0 if None)
        ed_first_array = np.array([x if x is not None else 0 for x in results['ED_dissipation_firstCycle']])
        psi_first_data = (ed_first_array / cs_array).tolist()
        psi_last_data = psi_first_data  # Same as first
        psi_plot_sample_types = sample_types
        psi_plot_colors = sample_colors
        psi_plot_unit_cells = total_unit_cells_array
        psi_title_suffix = " (First Cycle Only)"
        # Store psi values
        results['psi_firstCycle'] = psi_first_data
        results['psi_lastCycle'] = psi_last_data
    
    # First/Last cycle comparison plot for frictional synergy
    _create_first_last_cycle_plot(
        psi_plot_sample_types, psi_first_data, psi_last_data,
        np.array(psi_plot_unit_cells), psi_plot_colors,
        'Frictional Synergy (ψ) (J/contacts)', 'Total Unit Cells',
        f'Frictional Synergy vs Total Unit Cells{psi_title_suffix}', 'psi_vs_unit_cells',
        plots_folder, plot_style, verbose
    )
    
    # Combined normalized bar plot for frictional synergy first vs last cycle
    fig_psi_bar, ax = plt.subplots(figsize=plot_style.get('figsize', (12, 6)))
    
    # Bar settings
    bar_width = 0.35
    n_samples = len(psi_plot_sample_types)
    x_positions = np.arange(n_samples)
    
    for i, sample_type in enumerate(psi_plot_sample_types):
        # First cycle bar
        ax.bar(x_positions[i] - bar_width/2, psi_first_data[i], 
               width=bar_width, color=psi_plot_colors[i], 
               edgecolor='black', linewidth=1, 
               hatch='', label=f'{sample_type} First' if i == 0 else '')
        
        # Last cycle bar (may be same as first if no multicycle data)
        ax.bar(x_positions[i] + bar_width/2, psi_last_data[i], 
               width=bar_width, color=psi_plot_colors[i], 
               edgecolor='black', linewidth=1, 
               hatch='///', label=f'{sample_type} Last' if i == 0 else '')
    
    # Set labels and title
    ax.set_xlabel('Sample Type', fontsize=plot_style.get('label_size', 12), 
                  fontfamily=plot_style.get('font_family', 'Helvetica'))
    ax.set_ylabel('Frictional Synergy (ψ) (J/contacts)', 
                  fontsize=plot_style.get('label_size', 12), 
                  fontfamily=plot_style.get('font_family', 'Helvetica'))
    ax.set_title(f'Frictional Synergy First vs Last Cycle{psi_title_suffix}', 
                 fontsize=plot_style.get('title_size', 14), 
                 fontfamily=plot_style.get('font_family', 'Helvetica'))
    ax.set_xticks(x_positions)
    ax.set_xticklabels(psi_plot_sample_types, fontsize=plot_style.get('tick_size', 10), rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Create legend for categories
    handles = [plt.Rectangle((0,0),1,1, color='gray', alpha=0.5, hatch=''), 
               plt.Rectangle((0,0),1,1, color='gray', alpha=0.5, hatch='///')]
    ax.legend(handles, ['First Cycle', 'Last Cycle'], 
              fontsize=plot_style.get('legend_size', 10), loc='best')
    
    plt.tight_layout()
    
    save_figure(fig_psi_bar, plots_folder, 'psi_first_last_cycle_bar', 
               plot_style['dpi'], plot_style['format'])
    plt.close(fig_psi_bar)
    
    # ========================================================================
    # Plot 8: Topological Locking Efficiency (λ) = cooperative_gain_factor/cs_density
    # ========================================================================
    if verbose:
        print("  Creating Topological Locking Efficiency (λ) plots...")
    
    # Calculate λ values
    lambda_values = cg_array / cs_density_array
    results['lambda_values'] = lambda_values.tolist()
    
    _create_bar_and_scatter_with_line(
        sample_types, lambda_values, total_unit_cells_array, sample_colors,
        'Topological Locking Efficiency (λ)', 'Total Unit Cells', 
        'Topological Locking Efficiency', 'lambda_vs_unit_cells',
        plots_folder, plot_style, verbose=False
    )
    
    # ========================================================================
    # Plots 9 & 10: Yield Stress and Plateau Modulus
    # ========================================================================
    _create_bar_and_scatter_with_line(
        sample_types, ys_array, total_unit_cells_array, sample_colors,
        'Yield Stress (MPa)', 'Total Unit Cells', 'Yield Stress',
        'yield_stress_vs_unit_cells', plots_folder, plot_style, verbose
    )
    
    _create_bar_and_scatter_with_line(
        sample_types, pm_array, total_unit_cells_array, sample_colors,
        'Plateau Modulus (MPa)', 'Total Unit Cells', 'Plateau Modulus',
        'plateau_modulus_vs_unit_cells', plots_folder, plot_style, verbose
    )
    
    # ========================================================================
    # Save friction analysis results to sample_metadata.json
    # ========================================================================
    
    if verbose:
        print("\nSaving friction analysis results to sample_metadata.json...")
    
    # Consolidate all friction analysis metrics for each sample type
    friction_analysis_results = {}
    
    for i, sample_type in enumerate(sample_types):
        # All extracted friction analysis parameters
        analysis_results = {
            'stiffness_contrast_ratio': results['stiffness_contrast_ratio'][i],
            'cooperative_gain_factor': results['cooperative_gain_factor'][i],
            'yield_stress': results['yield_stress'][i],
            'plateau_modulus': results['plateau_modulus'][i],
            'SEA_dissipation_firstCycle': results['SEA_dissipation_firstCycle'][i],
            'SEA_dissipation_lastCycle': results['SEA_dissipation_lastCycle'][i],
            'ED_dissipation_firstCycle': results['ED_dissipation_firstCycle'][i],
            'ED_dissipation_lastCycle': results['ED_dissipation_lastCycle'][i],
            'sdc_firstCycle': results['sdc_firstCycle'][i],
            'sdc_lastCycle': results['sdc_lastCycle'][i],
            'cs': results['cs'][i],
            'cs_density': results['cs_density'][i],
            'total_unit_cells': results['total_unit_cells'][i],
            'psi_firstCycle': results['psi_firstCycle'][i],
            'psi_lastCycle': results['psi_lastCycle'][i],
            'lambda_value': results['lambda_values'][i]
        }
        
        friction_analysis_results[sample_type] = analysis_results
    
    # Save to sample_metadata.json under 'friction_analysis_results' property
    AddSampleMetadataProperty(
        sample_metadata_path,
        'friction_analysis_results',
        friction_analysis_results,
        overwrite=True
    )
    
    if verbose:
        print(f"✓ Friction analysis results saved to sample_metadata.json")
        print(f"  Property: 'friction_analysis_results'")
        print(f"  Metrics saved: stiffness_contrast_ratio, cooperative_gain_factor, yield_stress, plateau_modulus, SEA_dissipation_firstCycle, SEA_dissipation_lastCycle, ED_dissipation_firstCycle, ED_dissipation_lastCycle, sdc_firstCycle, sdc_lastCycle, cs, cs_density, total_unit_cells, psi_firstCycle, psi_lastCycle, lambda_value")
        if multicycle_sample_types:
            print(f"  Samples with multicycle data: {multicycle_sample_types}")
        else:
            print(f"  Note: psi values calculated from first cycle data only")
        print(f"  Total samples processed: {list(friction_analysis_results.keys())}")
    
    # ========================================================================
    # Save results to JSON file
    # ========================================================================
    
    # Prepare results dictionary for JSON export
    results_to_save = {
        'status': 'success',
        'sample_types': sample_types,
        'friction_analysis_results': friction_analysis_results,
        'all_metrics': {
            'cs': results['cs'],
            'cs_density': results['cs_density'],
            'psi_firstCycle': results['psi_firstCycle'],
            'psi_lastCycle': results['psi_lastCycle'],
            'lambda_values': results['lambda_values'],
            'stiffness_contrast_ratio': results['stiffness_contrast_ratio'],
            'cooperative_gain_factor': results['cooperative_gain_factor'],
            'yield_stress': results['yield_stress'],
            'plateau_modulus': results['plateau_modulus'],
            'SEA_dissipation_firstCycle': results['SEA_dissipation_firstCycle'],
            'SEA_dissipation_lastCycle': results['SEA_dissipation_lastCycle'],
            'ED_dissipation_firstCycle': results['ED_dissipation_firstCycle'],
            'ED_dissipation_lastCycle': results['ED_dissipation_lastCycle'],
            'sdc_firstCycle': results['sdc_firstCycle'],
            'sdc_lastCycle': results['sdc_lastCycle']
        },
        'plots_folder': str(plots_folder)
    }
    
    # Save to JSON file using centralized utility
    results_path = save_analysis_results(
        results_dict=results_to_save,
        output_folder=output_paths['analysis'],
        filename='results.json',
        backup=False,
        verbose=verbose
    )
    
    if verbose:
        print("\n" + "=" * 70)
        print("✓ Friction analysis complete")
        print(f"  Plots saved to: {plots_folder}")
        print(f"  Friction features saved to sample_metadata.json")
        print("=" * 70)
    
    return results_to_save


# ============================================================================
# Standalone execution
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Friction and damping analysis for textile materials'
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
    if not config_path.exists():
        print(f"❌ Configuration path not found: {config_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("FRICTION ANALYSIS")
    print("=" * 70)
    
    try:
        results = run_friction_analysis(config_path, verbose=True)
        print(f"\n✓ Analysis complete. Processed {len(results)} sample types.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
