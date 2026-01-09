"""
Energy Absorption Analysis

Analyzes energy absorption metrics from Breakage tests:
- SEA (Specific Energy Absorption): Energy per unit mass
- Volumetric Energy Density: Energy per unit volume
- Energy Absorption Efficiency: Ratio to ideal energy
- Cushion Curve: Stress vs energy density relationship

This module processes force-displacement and stress-strain data
to extract energy-based mechanical properties.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Optional
from pathlib import Path
import json
from scipy import interpolate

from metatextile_mechanalyzer.core.json_utils import load_json, save_analysis_results
from metatextile_mechanalyzer.core.sample_metadata import (
    GetSampleMetadata,
    AddSampleMetadataProperty,
    GetSampleTypeRepresentativeColor,
)
from metatextile_mechanalyzer.analysis.utils.config_utils import (
    GetSampleTypes,
    GetData,
    get_plot_style
)
from metatextile_mechanalyzer.analysis.utils.curve_analysis import (
    sample_curve,
    compute_stress_from_force
)
from metatextile_mechanalyzer.analysis.utils.energy_utils import (
    compute_SEA,
    compute_volumetric_energy,
    compute_energy_efficiency
)
from metatextile_mechanalyzer.analysis.utils.plot_utils import (
    _plot_normalized_with_reference,
    combined_normalized_bar_plot_with_reference,
    _plot_XY_data
)
from metatextile_mechanalyzer.analysis.utils.output_utils import (
    get_analysis_output_folder,
    save_figure
)


def analyze_single_test(
    df,
    sample_type: str,
    config: Dict,
    verbose: bool = False
) -> Dict:
    """
    Analyze energy absorption for a single test.
    
    Parameters
    ----------
    df : pd.DataFrame
        Test data with columns for strain, force, etc.
    sample_type : str
        Sample type identifier
    config_file : Path
        Path to analysis_config.json
    verbose : bool
        Print progress
        
    Returns
    -------
    results : dict
        Dictionary containing:
        - strain_sampled, SEA_sampled, energy_density_sampled, efficiency_sampled
        - SEA_total, energy_density_total
        - mass, equivalent_area
    """
    # Get sample metadata
    
    sample_metadata_path = config['sample_metadata_path']
    metadata = GetSampleMetadata(sample_type, sample_metadata_path)
    
    mass = metadata.get('mass', None)
    equivalent_area = metadata.get('equivalent_area', None)
    
    if mass is None:
        raise ValueError(f"Mass not found in metadata for {sample_type}")
    if equivalent_area is None:
        raise ValueError(f"Equivalent area not found in metadata for {sample_type}")
    
    # Extract data from DataFrame
    # Expected columns: "(mm/mm)" for strain, "(N normalized)" for force
    strain = df['(mm/mm)'].values
    force = df['(N normalized)'].values
    displacement = df['(mm)'].values
    
    # Truncate data at maximum force value
    max_force_idx = np.argmax(force)
    strain = strain[:max_force_idx + 1]
    force = force[:max_force_idx + 1]
    displacement = displacement[:max_force_idx + 1]
    
    # Compute stress from force
    stress = compute_stress_from_force(force, equivalent_area)
    
    # Sample the curves for plotting (102 points)
    displacement_sampled, force_sampled,_ = sample_curve(displacement, force)
    strain_sampled, stress_sampled,_ = sample_curve(strain, stress)

    # Compute energy metrics on complete data
    sea_full, sea_total = compute_SEA(displacement, force, mass)
    energy_density_full, energy_density_total = compute_volumetric_energy(strain, stress)
    efficiency_full = compute_energy_efficiency(strain, stress, energy_density_full)
    
    # Compute energy metrics on sampled data
    SEA_sampled, SEA_total_sampled = compute_SEA(displacement_sampled, force_sampled, mass)
    energy_density_sampled, energy_density_total_sampled = compute_volumetric_energy(strain_sampled, stress_sampled)
    efficiency_sampled = compute_energy_efficiency(
        strain_sampled, stress_sampled, energy_density_sampled
    )

    if verbose:
        print(f"    SEA (full): {sea_total:.3f} J/g")
        print(f"    Energy Density (full): {energy_density_total:.3f} J/m³")
        print(f"    SEA (sampled): {SEA_total_sampled:.3f} J/g")
        print(f"    Energy Density (sampled): {energy_density_total_sampled:.3f} J/m³")
    
    return {
        'strain': strain,
        'stress': stress,
        'SEA_full': sea_full,
        'energy_density_full': energy_density_full,
        'efficiency_full': efficiency_full,
        'strain_sampled': strain_sampled,
        'stress_sampled': stress_sampled,
        'SEA_sampled': SEA_sampled,
        'energy_density_sampled': energy_density_sampled,
        'efficiency_sampled': efficiency_sampled,
        'n_samples': 1,
        'mass': mass,
        'equivalent_area': equivalent_area
    }


def analyze_sample_type(
    config: Dict,
    sample_type: str,
    breakage_data: Dict,
    verbose: bool = False
) -> Dict:
    """
    Analyze energy absorption for all tests of a given sample type.
    
    Computes mean and standard deviation across multiple tests if available.
    Returns single values if only one test exists.
    
    Parameters
    ----------
    config_file : Path
        Path to analysis_config.json
    sample_type : str
        Sample type identifier
    breakage_data : dict
        Dictionary from GetData with structure {sample_type: [(path, df), ...]}
    verbose : bool
        Print progress
        
    Returns
    -------
    results : dict
        Dictionary containing mean (and std if multiple tests):
        - strain_sampled (common x-axis)
        - SEA_sampled_mean, SEA_sampled_std
        - energy_density_sampled_mean, energy_density_sampled_std
        - efficiency_sampled_mean, efficiency_sampled_std
        - SEA_total_mean, SEA_total_std
        - energy_density_total_mean, energy_density_total_std
        - n_samples (number of tests)
    """
    # Get test data for this sample type
    if sample_type not in breakage_data:
        raise ValueError(f"No Breakage test data found for {sample_type}")
    
    test_list = breakage_data[sample_type]  # List of (Path, DataFrame) tuples
    
    if verbose:
        print(f"  Analyzing {sample_type}: {len(test_list)} test(s)")
    
    # Analyze each test
    all_test_results = []
    for file_path, df in test_list:
        print(f"    Processing test file: {file_path.name}")
        try:
            result = analyze_single_test(
                df, sample_type, config, verbose=verbose
            )
            #print(f"result keys: {result.keys()}")
            all_test_results.append(result)
        except Exception as e:
            if verbose:
                print(f"Error in test {file_path.name}: {e}")   
            continue
    
    if len(all_test_results) == 0:
        raise ValueError(f"No valid tests found for {sample_type}")
    
    n_samples = len(all_test_results)
    
    if verbose:
        print(f"    {sample_type}: {n_samples} test(s) processed")
    
    if n_samples == 1:
        # Single test - add _mean suffix and None std to match expected structure
        return all_test_results[0]
        
    # Multiple tests - compute mean and std
    # Find common strain range across all tests
    all_strains = [r['strain'] for r in all_test_results]
    min_strain = min(s[0] for s in all_strains)  # All start at same point usually
    max_strain = min(s[-1] for s in all_strains)  # Use minimum of max strains
    
    # Create common strain grid (use same number of points as sampled data)
    n_points = len(all_test_results[0]['strain_sampled'])
    common_strain = np.linspace(min_strain, max_strain, n_points)
    
    # Interpolate all results to common strain grid
    interpolated_results = []
    for result in all_test_results:
        interp_stress = np.interp(common_strain, result['strain'], result['stress'])
        interp_sea = np.interp(common_strain, result['strain'], result['SEA_full'])
        interp_energy_density = np.interp(common_strain, result['strain'], result['energy_density_full'])
        interp_efficiency = np.interp(common_strain, result['strain'], result['efficiency_full'])
        
        interpolated_results.append({
            'stress': interp_stress,
            'SEA_full': interp_sea,
            'energy_density_full': interp_energy_density,
            'efficiency_full': interp_efficiency
        })
    
    # Use common strain array
    strain = common_strain
    strain_sampled = all_test_results[0]['strain_sampled']
    
    # Stack interpolated results - full data
    stress_full_stack = np.array([r['stress'] for r in interpolated_results])
    SEA_full_stack = np.array([r['SEA_full'] for r in interpolated_results])
    energy_density_full_stack = np.array([r['energy_density_full'] for r in interpolated_results])
    efficiency_full_stack = np.array([r['efficiency_full'] for r in interpolated_results])
    
    # Stack all results - sampled data
    stress_sampled_stack = np.array([r['stress_sampled'] for r in all_test_results])
    SEA_sampled_stack = np.array([r['SEA_sampled'] for r in all_test_results])
    energy_density_sampled_stack = np.array([r['energy_density_sampled'] for r in all_test_results])
    efficiency_sampled_stack = np.array([r['efficiency_sampled'] for r in all_test_results])
    
    # Compute mean and std
    return {
        'strain': strain,
        'stress': np.mean(stress_full_stack, axis=0),
        'SEA_full': np.mean(SEA_full_stack, axis=0),
        'SEA_full_std': np.std(SEA_full_stack, axis=0),
        'energy_density_full': np.mean(energy_density_full_stack, axis=0),
        'energy_density_full_std': np.std(energy_density_full_stack, axis=0),
        'efficiency_full': np.mean(efficiency_full_stack, axis=0),
        'efficiency_full_std': np.std(efficiency_full_stack, axis=0),
        'strain_sampled': strain_sampled,
        'stress_sampled': np.mean(stress_sampled_stack, axis=0),
        'SEA_sampled': np.mean(SEA_sampled_stack, axis=0),
        'SEA_sampled_std': np.std(SEA_sampled_stack, axis=0),
        'energy_density_sampled': np.mean(energy_density_sampled_stack, axis=0),
        'energy_density_sampled_std': np.std(energy_density_sampled_stack, axis=0),
        'efficiency_sampled': np.mean(efficiency_sampled_stack, axis=0),
        'efficiency_sampled_std': np.std(efficiency_sampled_stack, axis=0),
        'n_samples': n_samples,
        'mass': all_test_results[0]['mass'],
        'equivalent_area': all_test_results[0]['equivalent_area']
    }


def create_energy_metric_plots(
    all_results: Dict,
    metric_name: str,
    metric_label: str,
    unit: str,
    data_type: str,
    sample_colors: Dict,
    plot_style: Dict,
    output_folder: Path,
    sample_metadata_path: Path,
    verbose: bool = False
) -> Tuple[List[str], Dict]:
    """
    Create all 6 plots (A-F) for a given energy metric.
    
    Parameters
    ----------
    all_results : dict
        Results from analyze_sample_type
    metric_name : str
        Internal name ('SEA', 'energy_density', 'efficiency')
    metric_label : str
        Display name for plots
    unit : str
        Unit string for ylabel
    data_type : str
        'sampled' or 'full'
    sample_colors : dict
        Sample type color mapping
    plot_style : dict
        Plot style configuration
    output_folder : Path
        Where to save plots
    sample_metadata_path : Path
        Path to sample_metadata.json
    verbose : bool
        Print progress
    plot_sampled : bool
        Whether to create plots for sampled data
        
    Returns
    -------
    plot_paths : list
        List of created plot filenames
    metric_values : dict
        Dictionary with calculated metric values at specific strains
    """
    # Prepare data dictionaries
    x_data_dict = {}
    y_data_dict = {}
    y_std_dict = {}
    
    strain_key = 'strain_sampled' if data_type == 'sampled' else 'strain'
    metric_key = f'{metric_name}_{data_type}'
    std_key = f'{metric_name}_{data_type}_std'
    
    for sample_type, results in all_results.items():
        x_data_dict[sample_type] = results[strain_key]
        y_data_dict[sample_type] = results[metric_key]
        if std_key in results and results[std_key] is not None:
            y_std_dict[sample_type] = results[std_key]
        else:
            y_std_dict[sample_type] = np.zeros_like(results[metric_key])
    
    plot_paths = []
    metric_values = {}  # To store calculated values for JSON export
    
    if verbose:
        print(f'    Creating Plot A: {metric_label} vs Strain (Linear)...')
    
    # ========================================================================
    # Plot A & B: Metric vs Strain (Linear and Log)
    # ========================================================================
    
    # Linear scale
    fig_A = _plot_normalized_with_reference(
        x_data_dict=x_data_dict,
        y_data_dict=y_data_dict,
        #y_std_dict=y_std_dict,
        sample_colors=sample_colors,
        xlabel='Normalized Strain (-)',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} vs Strain',
        figsize=(10, 6),
        x_log_scale=False,
        y_log_scale=False,
        plot_style=plot_style,
        fill_below=True
    )
    plot_name = f'{metric_name}_{data_type}_vs_strain_linear'
    save_figure(fig_A, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_A)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot A created: {plot_name}.png')
    
    if verbose:
        print(f'    Creating Plot B: {metric_label} vs Strain (Log)...')
    
    # Log scale
    fig_B = _plot_normalized_with_reference(
        x_data_dict=x_data_dict,
        y_data_dict=y_data_dict,
        #y_std_dict=y_std_dict,
        sample_colors=sample_colors,
        xlabel='Normalized Strain (-)',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} vs Strain',
        figsize=(10, 6),
        x_log_scale=False,
        y_log_scale=True,
        plot_style=plot_style,
        fill_below=True
    )
    plot_name = f'{metric_name}_{data_type}_vs_strain_log'
    save_figure(fig_B, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_B)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot B created: {plot_name}.png')
        print(f'    Creating Plot A_2: {metric_label} vs Strain (Linear) not normalized...')
    # Linear scale
    fig_A_2 = _plot_XY_data(
        x_data_dict=x_data_dict,
        y_data_dict=y_data_dict,
        #y_std_dict=y_std_dict,
        sample_colors=sample_colors,
        xlabel='Strain (-)',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} vs Strain',
        figsize=(10, 6),
        x_log_scale=False,
        y_log_scale=False,
        plot_style=plot_style,
        fill_below=True
    )
    plot_name = f'{metric_name}_{data_type}_vs_strain_linear_not_normalized'
    save_figure(fig_A_2, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_A_2)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot A_2 created: {plot_name}.png')
        print(f'    Creating Plot B_2: {metric_label} vs Strain (Log) not normalized...')
    
    # Log scale
    fig_B_2 = _plot_XY_data(
        x_data_dict=x_data_dict,
        y_data_dict=y_data_dict,
        #y_std_dict=y_std_dict,
        sample_colors=sample_colors,
        xlabel='Strain (-)',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} vs Strain',
        figsize=(10, 6),
        x_log_scale=False,
        y_log_scale=True,
        plot_style=plot_style,
        fill_below=True
    )
    plot_name = f'{metric_name}_{data_type}_vs_strain_log_not_normalized'
    save_figure(fig_B_2, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_B_2)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot B_2 created: {plot_name}.png')
    # ========================================================================
    # Plot C & D: Metric at Deformation Levels (0-20-40-60-80-100%)
    # ========================================================================
    
    if verbose:
        print(f'    Creating Plot C: {metric_label} at Intervals (Linear)...')
    
    # Prepare data for bar plots
    x_labels = ['20%', '40%', '60%', '80%', '100%']
    
    y_data_bar = {}
    ref_x_data = {}
    
    for sample_type, results in all_results.items():
        strain = results[strain_key]
        metric_array = results[metric_key]
        metric_std = results.get(std_key)
        max_strain = strain[-1]
        
        # Find metric values at specific strain percentages
        metric_vals_list = []
        strains_at_pct = []
        std_vals_list = []
        
        # Initialize metric_values dict for this sample if not exists
        if sample_type not in metric_values:
            metric_values[sample_type] = {}
        
        for pct in [20, 40, 60, 80, 100]:
            target_strain = (pct / 100.0) * max_strain
            # Find closest index
            idx = np.argmin(np.abs(strain - target_strain))
            metric_val = float(metric_array[idx])
            strain_val = float(strain[idx])
            std_val = float(metric_std[idx]) if metric_std is not None else None
            
            metric_vals_list.append(metric_val)
            strains_at_pct.append(strain_val)
            std_vals_list.append(std_val)
        
        # Store as arrays for consolidated metadata
        metric_values[sample_type]['percent_values'] = metric_vals_list
        metric_values[sample_type]['percent_strains'] = strains_at_pct
        metric_values[sample_type]['percent_stds'] = std_vals_list
        metric_values[sample_type]['unit'] = unit
        
        # Store as simple dictionary - y_data_bar[sample][category_name] = array
        y_data_bar[sample_type] = {metric_label: np.array(metric_vals_list)}
        ref_x_data[sample_type] = {'Strain': np.array(strains_at_pct)}
    
    # Note: Individual properties are no longer saved here.
    # All data is consolidated into energy_and_recovery_features at the end of run_absorption_analysis
    
    # Linear scale
    fig_C = combined_normalized_bar_plot_with_reference(
        x_data_dict=x_labels,  # Use string labels directly
        y_data_dict=y_data_bar,
        sample_colors=sample_colors,
        xlabel='Deformation Level',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} at Deformation Intervals',
        figsize=(14, 6),
        log_scale=False,
        plot_style=plot_style,
        add_reference_plot=True,
        reference_y_data_dict=ref_x_data,
        reference_xlabel='Strain (-)'
    )
    plot_name = f'{metric_name}_{data_type}_intervals_linear'
    save_figure(fig_C, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_C)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot C created: {plot_name}.png')
    
    if verbose:
        print(f'    Creating Plot D: {metric_label} at Intervals (Log)...')
    
    # Log scale
    fig_D = combined_normalized_bar_plot_with_reference(
        x_data_dict=x_labels,  # Use string labels directly
        y_data_dict=y_data_bar,
        sample_colors=sample_colors,
        xlabel='Deformation Level',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} at Deformation Intervals',
        figsize=(14, 6),
        log_scale=True,
        plot_style=plot_style,
        add_reference_plot=True,
        reference_y_data_dict=ref_x_data,
        reference_xlabel='Strain (-)'
    )
    plot_name = f'{metric_name}_{data_type}_intervals_log'
    save_figure(fig_D, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_D)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot D created: {plot_name}.png')
    
    # ========================================================================
    # Plot E & F: Metric at Key Strain Points (yield, jamming, total)
    # ========================================================================
    
    if verbose:
        print(f'    Creating Plot E: {metric_label} at Key Strains (Linear)...')
    """
    # Prepare data for bar plots
    if metric_name == 'efficiency':
        # For efficiency, add pre-yield point
        x_labels_key = ['Pre-yield', 'Yield', 'Jamming', 'Total']
    else:
        x_labels_key = ['Yield', 'Jamming', 'Total']
    """
    x_labels_key = ['Yield', 'Jamming', 'Total']
    y_data_key = {}
    ref_x_data_key = {}
    
    for sample_type, results in all_results.items():
        strain = results[strain_key]
        metric_array = results[metric_key]
        metric_std = results.get(std_key)
        
        metric_values_key = []
        strains_key = []
        std_vals_key = []
        
        # Get metadata
        metadata = GetSampleMetadata(sample_type, sample_metadata_path)
        """
        if metric_name == 'efficiency':
            # Pre-yield strain (halfway between start and yield)
            yield_strain = metadata.get('yield_strain', 0.1 * strain[-1])
            pre_yield_strain = yield_strain / 20
            idx = np.argmin(np.abs(strain - pre_yield_strain))
            metric_val = float(metric_array[idx])
            strain_val = float(strain[idx])
            std_val = float(metric_std[idx]) if metric_std is not None else None
            metric_values_key.append(metric_val)
            strains_key.append(strain_val)
            std_vals_key.append(std_val)
        """
        # Yield strain
        yield_strain = metadata.get('yield_strain', 0.1 * strain[-1])
        idx = np.argmin(np.abs(strain - yield_strain))
        metric_val = float(metric_array[idx])
        strain_val = float(strain[idx])
        std_val = float(metric_std[idx]) if metric_std is not None else None
        metric_values_key.append(metric_val)
        strains_key.append(strain_val)
        std_vals_key.append(std_val)
        
        # Jamming strain
        jamming_strain = metadata.get('jamming_strain', 0.5 * strain[-1])
        idx = np.argmin(np.abs(strain - jamming_strain))
        metric_val = float(metric_array[idx])
        strain_val = float(strain[idx])
        std_val = float(metric_std[idx]) if metric_std is not None else None
        metric_values_key.append(metric_val)
        strains_key.append(strain_val)
        std_vals_key.append(std_val)
        
        # Total value (final value)
        metric_val = float(metric_array[-1])
        strain_val = float(strain[-1])
        std_val = float(metric_std[-1]) if metric_std is not None else None
        metric_values_key.append(metric_val)
        strains_key.append(strain_val)
        std_vals_key.append(std_val)
        
        # Store as arrays for consolidated metadata
        metric_values[sample_type]['key_values'] = metric_values_key
        metric_values[sample_type]['key_strains'] = strains_key
        metric_values[sample_type]['key_stds'] = std_vals_key
        
        y_data_key[sample_type] = {metric_label: np.array(metric_values_key)}
        ref_x_data_key[sample_type] = {'Strain': np.array(strains_key)}
    
    # Note: Individual properties are no longer saved here.
    # All data is consolidated into energy_and_recovery_features at the end of run_absorption_analysis
    
    # Linear scale
    if metric_name == 'efficiency':
        plot_title = f'{metric_label} at Pre-yield, Yield, Jamming, and Total'
    else:
        plot_title = f'{metric_label} at Yield, Jamming, and Total'
    
    fig_E = combined_normalized_bar_plot_with_reference(
        x_data_dict=x_labels_key,  # Use string labels directly
        y_data_dict=y_data_key,
        sample_colors=sample_colors,
        xlabel='Key Strain Points',
        ylabel=f'{metric_label} ({unit})',
        title=plot_title,
        figsize=(14, 6),
        log_scale=False,
        plot_style=plot_style,
        add_reference_plot=True,
        reference_y_data_dict=ref_x_data_key,
        reference_xlabel='Strain (-)'
    )
    plot_name = f'{metric_name}_{data_type}_key_strains_linear'
    save_figure(fig_E, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_E)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot E created: {plot_name}.png')
    
    if verbose:
        print(f'    Creating Plot F: {metric_label} at Key Strains (Log)...')
    
    # Log scale
    fig_F = combined_normalized_bar_plot_with_reference(
        x_data_dict=x_labels_key,  # Use string labels directly
        y_data_dict=y_data_key,
        sample_colors=sample_colors,
        xlabel='Key Strain Points',
        ylabel=f'{metric_label} ({unit})',
        title=plot_title,
        figsize=(14, 6),
        log_scale=True,
        plot_style=plot_style,
        add_reference_plot=True,
        reference_y_data_dict=ref_x_data_key,
        reference_xlabel='Strain (-)'
    )
    plot_name = f'{metric_name}_{data_type}_key_strains_log'
    save_figure(fig_F, output_folder, plot_name,plot_style['dpi'],plot_style['format'])
    plt.close(fig_F)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot F created: {plot_name}.png')
    
    # ========================================================================
    # Plot G & H: Metric at Common Strain Points (based on min max strain)
    # ========================================================================
    
    if verbose:
        print(f'    Creating Plot G: {metric_label} at Common Strains (Linear)...')
    
    # Find the minimum maximum strain across all samples
    min_max_strain = min(results[strain_key][-1] for results in all_results.values())
    
    # Compute common target strains: 20%, 40%, 60%, 80%, 100% of min_max_strain
    percentages = [20, 40, 60, 80, 100]
    target_strains = np.array([pct / 100.0 * min_max_strain for pct in percentages])
    
    # Prepare data for bar plots
    x_labels_common = [f"{ts:.3f}" for ts in target_strains]  # Use formatted strain values as labels
    
    y_data_common = {}
    ref_x_data_common = {}
    
    for sample_type, results in all_results.items():
        strain = results[strain_key]
        metric_array = results[metric_key]
        metric_std = results.get(std_key)
        
        # Interpolate metric values at target strains
        metric_at_targets = np.interp(target_strains, strain, metric_array)
        std_at_targets = np.interp(target_strains, strain, metric_std) if metric_std is not None else np.zeros_like(target_strains)
        
        # Store for plotting
        y_data_common[sample_type] = {metric_label: metric_at_targets}
        ref_x_data_common[sample_type] = {'Strain': target_strains}  # Reference shows the common strains
    
    # Linear scale
    fig_G = combined_normalized_bar_plot_with_reference(
        x_data_dict=x_labels_common,
        y_data_dict=y_data_common,
        sample_colors=sample_colors,
        xlabel='Strain (-)',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} at Common Strain Points',
        figsize=(14, 6),
        log_scale=False,
        plot_style=plot_style,
        add_reference_plot=False
    )
    plot_name = f'{metric_name}_{data_type}_common_strains_linear'
    save_figure(fig_G, output_folder, plot_name, plot_style['dpi'], plot_style['format'])
    plt.close(fig_G)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot G created: {plot_name}.png')
    
    if verbose:
        print(f'    Creating Plot H: {metric_label} at Common Strains (Log)...')
    
    # Log scale
    fig_H = combined_normalized_bar_plot_with_reference(
        x_data_dict=x_labels_common,
        y_data_dict=y_data_common,
        sample_colors=sample_colors,
        xlabel='Strain (-)',
        ylabel=f'{metric_label} ({unit})',
        title=f'{metric_label} at Common Strain Points',
        figsize=(14, 6),
        log_scale=True,
        plot_style=plot_style,
        add_reference_plot=False
    )
    plot_name = f'{metric_name}_{data_type}_common_strains_log'
    save_figure(fig_H, output_folder, plot_name, plot_style['dpi'], plot_style['format'])
    plt.close(fig_H)
    plot_paths.append(plot_name)
    if verbose:
        print(f'    ✓ Plot H created: {plot_name}.png')
    
    return plot_paths, metric_values


def run_absorption_analysis(
    config_file: Path,
    verbose: bool = False
) -> Dict:
    """
    Run complete energy absorption analysis.
    
    Analyzes SEA, energy density, and efficiency from Breakage tests
    and creates comprehensive plots for both full and sampled data.
    
    Parameters
    ----------
    config_file : Path
        Path to analysis_config.json file
    verbose : bool
        Print detailed progress
        
    Returns
    -------
    results : dict
        Analysis results with paths to outputs
    """
    # Convert to Path if string
    config_file = Path(config_file)
    if config_file.is_dir():
        config_file = config_file / 'analysis_config.json'
    config = load_json(config_file)
    sample_metadata_path = Path(config['sample_metadata_path'])
    
    # Get Breakage test data organized by sample type
    breakage_data = GetData(config_file, 'Breakage', organize_by_sample=True)
    
    # ========================================================================
    # Get sample types that have Breakage data
    # ========================================================================
    
    all_sample_types = GetSampleTypes(config_file)
    sample_types = [st for st in all_sample_types if st in breakage_data]
    
    if verbose:
        print(f"\nAnalyzing energy absorption for {len(sample_types)} sample types")
        print(f"Sample types: {sample_types}")
        if len(sample_types) < len(all_sample_types):
            missing = set(all_sample_types) - set(sample_types)
            print(f"Skipped {len(missing)} sample types with no Breakage data: {sorted(missing)}")
        
    # ========================================================================
    # Process each sample type
    # ========================================================================
    
    all_results = {}
    
    for sample_type in sample_types:
        try:
            results = analyze_sample_type(
                config,
                sample_type,
                breakage_data,
                verbose=verbose
            )
            all_results[sample_type] = results
        except Exception as e:
            if verbose:
                print(f"Error analyzing {sample_type}: {e}")
            continue
    
    if len(all_results) == 0:
        raise ValueError("No sample types successfully analyzed")
    
    if verbose:
        total_tests = sum(r['n_samples'] for r in all_results.values())
        print(f"\nSuccessfully analyzed {len(all_results)} sample types ({total_tests} tests total)")
    
    # ========================================================================
    # Create output folders
    # ========================================================================
    
    output_paths = get_analysis_output_folder(config_file, 'energy_and_recovery', 'absorption_analysis')
    output_folder = output_paths['plots']
    
    # Create subfolder for sampled data plots
    output_folder_sampled = output_folder / 'sampled'
    output_folder_sampled.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # Prepare data for plotting
    # ========================================================================
    
    # Get plot style and colors
    plot_style = get_plot_style(config_file)
    sample_colors = [GetSampleTypeRepresentativeColor(sample_metadata_path, st) for st in sample_types]
    sample_colors = dict(zip(all_results.keys(), sample_colors))
    
    # ========================================================================
    # Plotting and properties saving for each metric
    # ========================================================================
    
    # Define metrics to process
    metrics = [
        {'name': 'SEA', 'label': 'Specific Energy Absorption', 'unit': 'J/g'},
        {'name': 'energy_density', 'label': 'Energy Density', 'unit': 'J/m³'},
        {'name': 'efficiency', 'label': 'Energy Efficiency', 'unit': '-'}
    ]
    
    all_plot_paths = {}
    all_metric_values = {}  # Store all calculated metric values
    
    for metric_info in metrics:
        metric_name = metric_info['name']
        metric_label = metric_info['label']
        unit = metric_info['unit']
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Processing {metric_label}")
            print(f"{'='*70}")
        
        # Process full data (always)
        if verbose:
            print(f"\n  Creating plots for full data...")
        
        # Create plots for full data
        plot_paths_full, metric_vals_full = create_energy_metric_plots(
            all_results=all_results,
            metric_name=metric_name,
            metric_label=metric_label,
            unit=unit,
            data_type='full',
            sample_colors=sample_colors,
            plot_style=plot_style,
            output_folder=output_folder,
            sample_metadata_path=sample_metadata_path,
            verbose=verbose
        )
        
        # Store plot paths
        all_plot_paths[f'{metric_name}_full'] = plot_paths_full
        
        # Store metric values
        all_metric_values[f'{metric_name}_full'] = metric_vals_full
        
        if verbose:
            print(f"  ✓ Created {len(plot_paths_full)} plots for {metric_name} (full)")
        
        # Process sampled data (always created but saved in subfolder)
        if verbose:
            print(f"\n  Creating plots for sampled data...")
        
        # Create plots for sampled data - saved in sampled subfolder
        plot_paths_sampled, metric_vals_sampled = create_energy_metric_plots(
            all_results=all_results,
            metric_name=metric_name,
            metric_label=metric_label,
            unit=unit,
            data_type='sampled',
            sample_colors=sample_colors,
            plot_style=plot_style,
            output_folder=output_folder_sampled,
            sample_metadata_path=sample_metadata_path,
            verbose=verbose
        )
        
        # Store plot paths
        all_plot_paths[f'{metric_name}_sampled'] = plot_paths_sampled
        
        # Store metric values
        all_metric_values[f'{metric_name}_sampled'] = metric_vals_sampled
        
        if verbose:
            print(f"  ✓ Created {len(plot_paths_sampled)} plots for {metric_name} (sampled)")
    
    # Prepare data dictionaries
    stress_dict = {}
    energy_density_dict = {}
    stress_dict_sampled = {}
    energy_density_dict_sampled = {}
    y_std_dict = {}

    for sample_type, results in all_results.items():
        stress_dict[sample_type] = results['stress']
        energy_density_dict[sample_type] = results['energy_density_full']
        stress_dict_sampled[sample_type] = results['stress_sampled']
        energy_density_dict_sampled[sample_type] = results['energy_density_sampled']
        if 'energy_density_full_std' in results and results['energy_density_full_std'] is not None:
            y_std_dict[sample_type] = results['energy_density_full_std']
        else:
            y_std_dict[sample_type] = np.zeros_like(results['stress'])

    plot_name = f'energy_density_vs_stress_full'
    if verbose:
        print(f'Plotting Cumulative Energy Density vs Instantaneous Stress')
        print(f'    Creating Plot G: {plot_name}...')

    fig_G = _plot_normalized_with_reference(
        x_data_dict=energy_density_dict,
        y_data_dict=stress_dict,
        sample_colors=sample_colors,
        xlabel='Normalized Energy Density (-)',
        ylabel='Stress (MPa)',
        title='Normalized Cumulative Energy Density vs Instantaneous Stress',
        plot_style=plot_style,
        reference_label='Energy Density (J/m³)'
    )
    save_figure(fig_G, output_folder, plot_name, plot_style['dpi'], plot_style['format'])
    plt.close(fig_G)
    all_plot_paths['energy_density_vs_stress'] = [plot_name]
    if verbose:
        print(f'    ✓ Plot G created: {plot_name}.png')
    
    plot_name_log = f'Cushion Curve'
    if verbose:
        print(f'    Creating Plot H: {plot_name_log}...')
    fig_H = _plot_XY_data(
        x_data_dict=energy_density_dict,
        y_data_dict=stress_dict,
        sample_colors=sample_colors,
        xlabel='Energy Density (J/m³)',
        ylabel='Stress (MPa)',
        title='Cumulative Energy Density vs Instantaneous Stress',
        x_log_scale=False,
        y_log_scale=False,
        plot_style=plot_style
    )
    save_figure(fig_H, output_folder, plot_name_log, plot_style['dpi'], plot_style['format'])
    plt.close(fig_H)
    all_plot_paths['energy_density_vs_stress'] = [plot_name_log]
    if verbose:
        print(f'    ✓ Plot H created: {plot_name_log}.png')

    if verbose:
        total_plots = sum(len(paths) for paths in all_plot_paths.values())
        print(f"\n{'='*70}")
        print(f"Total plots created: {total_plots}")
        print(f"{'='*70}")
    

    # ========================================================================
    # Save results to JSON file
    # ========================================================================
    
    # Build results dictionary
    results_to_save = {
        'analysis_type': 'absorption_analysis',
        'test_type': 'Breakage',
        'sample_types_analyzed': list(all_results.keys()),
        'total_tests': sum(r['n_samples'] for r in all_results.values()),
        'sample_results': {},
        'plots_created': {}
    }
    
    # Add plot paths for all metrics
    for plot_key, plot_paths in all_plot_paths.items():
        for plot_name in plot_paths:
            # Determine if this is a sampled plot
            if 'sampled' in plot_key:
                plot_path = output_folder_sampled / f'{plot_name}.png'
            else:
                plot_path = output_folder / f'{plot_name}.png'
            results_to_save['plots_created'][plot_name] = str(plot_path)
    
    # Add sample-specific results (basic info only, detailed metrics are in sample_metadata.json)
    for sample_type, results in all_results.items():
        sample_results_summary = {
            'n_samples': results['n_samples'],
            'mass': results.get('mass'),
            'equivalent_area': results.get('equivalent_area')
        }
        
        # Add metric values for this sample type
        for metric_key, metric_vals in all_metric_values.items():
            if sample_type in metric_vals:
                sample_results_summary[metric_key] = metric_vals[sample_type]
        
        results_to_save['sample_results'][sample_type] = sample_results_summary
    
    # Save to JSON file using centralized utility
    results_path = save_analysis_results(
        results_dict=results_to_save,
        output_folder=output_paths['analysis'],
        filename='results.json',
        backup=False,
        verbose=verbose
    )
    
    # ========================================================================
    # Consolidate all energy & recovery features into single metadata property
    # ========================================================================
    
    if verbose:
        print("\nConsolidating energy & recovery features into sample_metadata.json...")
    
    # Consolidate all metric values for each sample type
    # Following the new array-based structure
    consolidated_features = {}
    
    for sample_type in all_results.keys():
        consolidated_features[sample_type] = {}
        
        # Add all metrics (from all_metric_values dict)
        for metric_key, metric_data in all_metric_values.items():
            if sample_type in metric_data:
                # metric_key is like 'SEA_full', 'SEA_sampled', 'energy_density_full', etc.
                sample_metrics = metric_data[sample_type]
                
                # Add percent interval data as arrays
                if 'percent_values' in sample_metrics:
                    consolidated_features[sample_type][f"strain_{metric_key}_percent"] = sample_metrics['percent_strains']
                    consolidated_features[sample_type][f"{metric_key}_percent"] = sample_metrics['percent_values']
                    consolidated_features[sample_type][f"{metric_key}_percent_std"] = sample_metrics['percent_stds']
                
                # Add key strain data as arrays
                if 'key_values' in sample_metrics:
                    consolidated_features[sample_type][f"strain_{metric_key}_key"] = sample_metrics['key_strains']
                    consolidated_features[sample_type][f"{metric_key}_key"] = sample_metrics['key_values']
                    consolidated_features[sample_type][f"{metric_key}_key_std"] = sample_metrics['key_stds']
    
    # Save consolidated features to metadata as a single property
    AddSampleMetadataProperty(
        sample_metadata_path,
        'energy_and_recovery_features',
        consolidated_features,
        overwrite=True
    )
    
    if verbose:
        print(f"✓ Energy & recovery features saved to sample_metadata.json")
        print(f"  Property: 'energy_and_recovery_features'")
        print(f"  Contains metrics: {list(all_metric_values.keys())}")
        print(f"  Total features per sample: {len(consolidated_features[list(consolidated_features.keys())[0]])}")
    
    return {
        'sample_results': all_results,
        'output_folder': str(output_folder),
        'plots_created': sum(len(paths) for paths in all_plot_paths.values()),
        'results_path': str(results_path)
    }


if __name__ == "__main__":
    # Example standalone usage
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run energy absorption analysis'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to analysis_config.json or config folder'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print detailed progress'
    )
    
    args = parser.parse_args()
    
    config_path = Path(args.config)
    
    print("=" * 70)
    print("ENERGY ABSORPTION ANALYSIS")
    print("=" * 70)
    
    try:
        results = run_absorption_analysis(config_path, verbose=True)
        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETE")
        print("=" * 70)
        print(f"Output folder: {results['output_folder']}")
        print(f"Plots created: {results['plots_created']}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
