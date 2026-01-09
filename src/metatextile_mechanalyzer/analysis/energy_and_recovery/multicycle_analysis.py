"""
Multicycle Analysis

Analyzes mechanical behavior across multiple loading cycles:
- Cyclic degradation and property evolution
- Cycle-to-cycle variability
- Stabilization behavior
- Progressive damage accumulation
- Ratcheting effects

This module processes multicycle test data to extract cyclic behavior
characteristics and long-term mechanical performance.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Optional, Union
from pathlib import Path
import json
import pandas as pd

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
    compute_stress_from_force
)
from metatextile_mechanalyzer.analysis.utils.plot_utils import (
    _plot_normalized_with_reference,
    _plot_XY_data,
    _create_bar_plot,
    create_statistical_plots,
    _plot_normalized_with_reference,
    combined_normalized_bar_plot_with_reference,
    create_comparative_XY_plot
)
from metatextile_mechanalyzer.analysis.utils.output_utils import get_analysis_output_folder
from metatextile_mechanalyzer.pretreatment.utils import GetMultiCycleSections
from metatextile_mechanalyzer.analysis.utils.energy_utils import (
    compute_SEA,
    compute_volumetric_energy
)

def analyze_single_cycle_as_multicycle(
    df: pd.DataFrame,
    sample_type: str,
    config: Dict,
    verbose: bool = False
) -> Dict[str, Union[np.ndarray, int]]:
    """
    Analyze a single cycle test and extract multicycle-style metrics for the first cycle.
    
    Parameters
    ----------
    df : pd.DataFrame
        Single cycle test data
    sample_type : str
        Sample type identifier
    config : Dict
        Analysis configuration
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Dictionary with multicycle-style results for a single cycle
    """
    if verbose:
        print(f"      Analyzing single cycle test as first cycle for {sample_type}")
    
    # Get sample metadata
    metadata = GetSampleMetadata(sample_type, config['sample_metadata_path'])
    
    # For single cycle tests, we need to extract the loading and unloading portions
    # Use GetMultiCycleSections with first=True to get the first cycle
    try:
        upload, download, remainder, stop = GetMultiCycleSections(df, first=True)
        
        if upload is None or len(upload) == 0:
            # If we can't extract cycles, treat the entire test as a single loading curve
            # This might happen with breakage tests that don't have clear unloading
            if verbose:
                print(f"        Could not extract loading/unloading cycles, treating as single loading curve")
            
            # For single loading curves, we can still compute some metrics
            # Use the entire curve as "upload" and create empty "download"
            upload = df.copy()
            download = pd.DataFrame()  # Empty download
            
        # Analyze the cycle
        res = analyze_cycle(upload, download, metadata, verbose=verbose)
        
        # Create results in multicycle format (single cycle)
        results = {
            'SEA_dissipation_per_cycle': np.array([res['dissipated_sea']]),
            'ED_dissipation_per_cycle': np.array([res['dissipated_volumetric_energy']]),
            'sdc_per_cycle': np.array([res['sdc']]),
            'secant_modulus_per_cycle': np.array([res.get('secant_modulus', 0)]),
            'recovery_ratio_per_cycle': np.array([res.get('recovery_ratio', 0)]),
            'recovery_ratio_deformation_per_cycle': np.array([res.get('recovery_ratio_deformation', 0)]),
            'deformation_ratio_per_cycle': np.array([res.get('deformation_ratio', 0)]),
            'cycle_counts': 1,
            'test_type': 'single_cycle'
        }
        
        # Add mean values (same as individual values for single cycle)
        for key in ['SEA_dissipation_per_cycle', 'ED_dissipation_per_cycle', 'sdc_per_cycle',
                   'secant_modulus_per_cycle', 'recovery_ratio_per_cycle', 'recovery_ratio_deformation_per_cycle', 'deformation_ratio_per_cycle']:
            results[f'{key}_mean'] = np.mean(results[key])
            results[f'{key}_std'] = np.std(results[key]) if len(results[key]) > 1 else 0
        
        return results
        
    except Exception as e:
        if verbose:
            print(f"        Error analyzing single cycle: {e}")
        # Return minimal results structure
        return {
            'SEA_dissipation_per_cycle': np.array([0]),
            'ED_dissipation_per_cycle': np.array([0]),
            'sdc_per_cycle': np.array([0]),
            'secant_modulus_per_cycle': np.array([0]),
            'recovery_ratio_per_cycle': np.array([0]),
            'recovery_ratio_deformation_per_cycle': np.array([0]),
            'deformation_ratio_per_cycle': np.array([0]),
            'cycle_counts': 1,
            'test_type': 'single_cycle_error',
            'SEA_dissipation_per_cycle_mean': 0,
            'SEA_dissipation_per_cycle_std': 0,
            'ED_dissipation_per_cycle_mean': 0,
            'ED_dissipation_per_cycle_std': 0,
            'sdc_per_cycle_mean': 0,
            'sdc_per_cycle_std': 0,
            'secant_modulus_per_cycle_mean': 0,
            'secant_modulus_per_cycle_std': 0,
            'recovery_ratio_per_cycle_mean': 0,
            'recovery_ratio_per_cycle_std': 0,
            'recovery_ratio_deformation_per_cycle_mean': 0,
            'recovery_ratio_deformation_per_cycle_std': 0,
            'deformation_ratio_per_cycle_mean': 0,
            'deformation_ratio_per_cycle_std': 0
        }


def analyze_cycle(
    df_load:pd.DataFrame,
    df_unload:pd.DataFrame,
    sample_metadata:Dict,
    verbose:bool=False,
) -> Dict:
    
    mass = sample_metadata.get('mass', None)
    equivalent_area = sample_metadata.get('equivalent_area', None)

    load_strain = df_load['(mm/mm)'].values
    load_displacement = df_load['(mm)'].values
    load_force = df_load['(N normalized)'].values
    load_stress = compute_stress_from_force(load_force, equivalent_area)
    unload_strain = df_unload['(mm/mm)'].values
    unload_displacement = df_unload['(mm)'].values
    unload_force = df_unload['(N normalized)'].values
    unload_stress = compute_stress_from_force(unload_force, equivalent_area)
    
    _,load_sea = compute_SEA(load_displacement, load_force, mass)
    _,unload_sea = compute_SEA(unload_displacement, unload_force, mass)
    dissipated_sea = load_sea - unload_sea
    _,load_volumetric_energy = compute_volumetric_energy(load_strain, load_stress)
    _,unload_volumetric_energy = compute_volumetric_energy(unload_strain, unload_stress)
    dissipated_volumetric_energy = load_volumetric_energy - unload_volumetric_energy
    sdc = (dissipated_sea / load_sea) * 100 if load_sea != 0 else None
    
    residual_strain = (unload_strain[-1] - load_strain[0]) * 100  # Convert to %
    recovery_ratio = 100.0 - residual_strain
    recovery_ratio = min(max(recovery_ratio, 0.0), 100.0)  # Clamp between 0-100%
    
    # New metric: recovery ratio normalized by deformation applied
    total_deformation = load_strain[-1] - load_strain[0]
    residual_deformation = unload_strain[-1] - load_strain[0]
    if total_deformation > 0:
        recovery_ratio_deformation = ((total_deformation - residual_deformation) / total_deformation) * 100
        recovery_ratio_deformation = min(max(recovery_ratio_deformation, 0.0), 100.0)  # Clamp between 0-100%
    else:
        recovery_ratio_deformation = 0.0
    
    deformation_ratio = (load_strain[-1] - load_strain[0])  # Convert to %
    secant_modulus = np.max(load_stress) / deformation_ratio if deformation_ratio != 0 else None

    return {
        'dissipated_sea': dissipated_sea,
        'dissipated_volumetric_energy': dissipated_volumetric_energy,
        'sdc': sdc,
        'recovery_ratio': recovery_ratio,
        'recovery_ratio_deformation': recovery_ratio_deformation,
        'deformation_ratio': deformation_ratio*100,
        'secant_modulus': secant_modulus
    }

def analyze_multicycle_test(
    df: pd.DataFrame,
    sample_type: str,
    config: Dict,
    verbose: bool = False
) -> Dict[str, Union[np.ndarray, int]]:
    
    if verbose:
        print(f"      Analyzing multicycle test for sample type: {sample_type}")

    # 1. Setup Result Containers (Empty numpy arrays)
    results_data = {
        'SEA_dissipation_per_cycle': np.array([]),
        'ED_dissipation_per_cycle': np.array([]),
        'sdc_per_cycle': np.array([]),
        'secant_modulus_per_cycle': np.array([]),
        'recovery_ratio_per_cycle': np.array([]),
        'recovery_ratio_deformation_per_cycle': np.array([]),
        'deformation_ratio_per_cycle': np.array([])
    }

    metadata = GetSampleMetadata(sample_type, config['sample_metadata_path'])

    # 2. Loop Setup
    # Treat the initial df as the first 'remainder'
    current_data = df  
    stop = False       
    n_cycles = 0

    # 3. Processing Loop
    while not stop:
        # Get next chunk and the new stop status
        upload, download, current_data, stop = GetMultiCycleSections(current_data)

        # CRITICAL SAFETY CHECK:
        # Even if stop is False, we must ensure 'upload' is not empty before analyzing.
        # If stop is True, we might still have one last valid cycle to process.
        if upload is None or len(upload) == 0:
            break

        # Analyze
        res = analyze_cycle(upload, download, metadata, verbose=verbose)

        # Store results - np.append returns new array, must capture
        results_data['SEA_dissipation_per_cycle'] = np.append(
            results_data['SEA_dissipation_per_cycle'], res['dissipated_sea']
        )
        results_data['ED_dissipation_per_cycle'] = np.append(
            results_data['ED_dissipation_per_cycle'], res['dissipated_volumetric_energy']
        )
        results_data['sdc_per_cycle'] = np.append(
            results_data['sdc_per_cycle'], res['sdc']
        )
        results_data['secant_modulus_per_cycle'] = np.append(
            results_data['secant_modulus_per_cycle'], res['secant_modulus']
        )
        results_data['recovery_ratio_per_cycle'] = np.append(
            results_data['recovery_ratio_per_cycle'], res['recovery_ratio']
        )
        results_data['recovery_ratio_deformation_per_cycle'] = np.append(
            results_data['recovery_ratio_deformation_per_cycle'], res['recovery_ratio_deformation']
        )
        results_data['deformation_ratio_per_cycle'] = np.append(
            results_data['deformation_ratio_per_cycle'], res['deformation_ratio']
        )
        
        n_cycles += 1

    # 4. Final Reporting
    if verbose:
        if n_cycles > 0:
            print(f"      Processed {n_cycles} cycles")
            print(f"        SEA Dissipation per cycle: {results_data['SEA_dissipation_per_cycle']}")
            print(f"        ED Dissipation per cycle: {results_data['ED_dissipation_per_cycle']}")
            print(f"        SDC per cycle: {results_data['sdc_per_cycle']}")
            print(f"        Secant Modulus per cycle: {results_data['secant_modulus_per_cycle']}")
            print(f"        Recovery Ratio per cycle: {results_data['recovery_ratio_per_cycle']}")
            print(f"        Recovery Ratio (deformation-normalized) per cycle: {results_data['recovery_ratio_deformation_per_cycle']}")
            print(f"        Deformation Ratio per cycle: {results_data['deformation_ratio_per_cycle']}")
        else:   
            print("⚠️  No cycles found in the multicycle test data")
    
    # Add the single integer value to the dict
    results_data['cycle_counts'] = n_cycles
    
    return results_data

def compute_average_and_std(
    data: Dict[str, Dict[str, np.ndarray]]
) -> Dict[str, np.ndarray]:
    """
    Compute average and standard deviation for multicycle data across tests.
    
    Following the pattern from absorption_analysis.py, this function stacks
    arrays from multiple tests and computes mean/std along axis 0.
    
    Parameters
    ----------
    data : dict
        Dictionary with test names as keys, each containing arrays per metric
        
    Returns
    -------
    averaged_data : dict
        Dictionary with mean and std numpy arrays for each metric
    """
    if not data:
        return {}

    # Get the first test to establish baseline keys and cycle count
    first_test_name = next(iter(data))
    first_test_data = data[first_test_name]
    n_cycles_baseline = first_test_data['cycle_counts']
    
    # Identify which keys are metrics (numpy arrays) vs metadata (numbers)
    metric_keys = [k for k, v in first_test_data.items() 
                   if isinstance(v, np.ndarray)]

    # Validate that all tests have the same number of cycles
    for name, test_data in data.items():
        count = test_data['cycle_counts']
        if count != n_cycles_baseline:
            raise ValueError(f"Mismatch in test '{name}': Expected {n_cycles_baseline} cycles, got {count}")

    # Stack arrays and compute statistics (following absorption_analysis pattern)
    averaged_data = {}
    
    for key in metric_keys:
        # Stack all tests for this metric (shape: n_tests × n_cycles)
        stacked = np.array([test_data[key] for test_data in data.values()])
        
        # Compute mean and std along axis 0 (across tests)
        averaged_data[key] = np.mean(stacked, axis=0)
        averaged_data[f"{key}_std"] = np.std(stacked, axis=0)

    # Keep the cycle count in the output for reference
    averaged_data['cycle_counts'] = n_cycles_baseline
    
    return averaged_data

def analyze_sample_type(
    config:Dict,
    sample_type:str,
    multicycle_tests:Dict,
    verbose:bool,
)-> Dict:
    """
    Analyze multicycle data for a specific sample type.
    
    Parameters
    ----------
    config : dict
        Analysis configuration dictionary
    sample_type : str
        Sample type to analyze
    multicycle_tests : dict
        Multicycle test data organized by sample type
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Dictionary containing analysis results for the sample type
    """

    # Get test data for this sample type
    if sample_type not in multicycle_tests:
        raise ValueError(f"No MultiCycle test data found for {sample_type}")
    
    if sample_type not in multicycle_tests:
        if verbose:
            print(f"⚠️  No multicycle data found for sample type: {sample_type}")
        return results
    
    test_list = multicycle_tests[sample_type]

    results = {}
    for file_path, df in test_list:
        print(f"    Processing test file: {file_path.name}")
        try:
            result = analyze_multicycle_test(
                df, sample_type,config, verbose=verbose
            )
            results[file_path.name] = result
        except Exception as e:
            print(f"      ❌ Error processing {file_path.name}: {e}")
            continue   
    
    if len(results) == 0:
        raise ValueError(f"No valid tests found for {sample_type}")
    n_samples = len(results)
    if verbose:
        print(f"    Completed analysis for {n_samples} tests of sample type: {sample_type}")
        
    if n_samples == 1:
        # Single test - add _mean suffix and None std to match expected structure
        return list(results.values())[0]
    
    # Multiple tests - compute mean and std
    return compute_average_and_std(results)


def create_multicycle_comparison_plots(
    all_results: Dict[str, Dict],
    sample_colors: Dict[str, str],
    plot_style: Dict,
    output_folder: Path,
    plot_format: str = 'png',
    plot_dpi: int = 300,
    verbose: bool = False
) -> Dict[str, Dict[str, Path]]:
    """
    Create comparison plots for all metrics across all sample types.
    
    For each metric, creates two types of plots:
    1. Bar plot: Shows metric values per cycle with grouped bars for each sample type
    2. XY scatter plot: Shows metric evolution across cycles with error bars
    
    Parameters
    ----------
    all_results : dict
        Dictionary {sample_type: results_dict} where results_dict contains
        metric arrays like 'SEA_dissipation_per_cycle' and 'SEA_dissipation_per_cycle_std'
    sample_colors : dict
        Dictionary {sample_type: color_hex}
    plot_style : dict
        Plot styling configuration
    output_folder : Path
        Folder to save plots
    plot_format : str
        Image format (png, pdf, etc.)
    plot_dpi : int
        DPI for saved figures
    verbose : bool
        Print progress messages
        
    Returns
    -------
    saved_plots : dict
        Dictionary {metric: {'bar': path, 'xy': path}}
    """
    # Define metrics to plot
    metrics_config = {
        'SEA_dissipation_per_cycle': {
            'ylabel': 'Specific Energy Absorption Dissipation (J/g)',
            'title_bar': 'SEA Dissipation per Cycle - Comparison',
            'title_xy': 'SEA Dissipation Evolution Across Cycles'
        },
        'ED_dissipation_per_cycle': {
            'ylabel': 'Volumetric Energy Density Dissipation (J/mm³)',
            'title_bar': 'Energy Density Dissipation per Cycle - Comparison',
            'title_xy': 'Energy Density Dissipation Evolution Across Cycles'
        },
        'sdc_per_cycle': {
            'ylabel': 'Specific Damping Capacity (%)',
            'title_bar': 'Specific Damping Capacity per Cycle - Comparison',
            'title_xy': 'Specific Damping Capacity Evolution Across Cycles'
        },
        'secant_modulus_per_cycle': {
            'ylabel': 'Secant Modulus (MPa)',
            'title_bar': 'Secant Modulus per Cycle - Comparison',
            'title_xy': 'Secant Modulus Evolution Across Cycles'
        },
        'recovery_ratio_per_cycle': {
            'ylabel': 'Recovery Ratio (%)',
            'title_bar': 'Recovery Ratio per Cycle - Comparison',
            'title_xy': 'Recovery Ratio Evolution Across Cycles'
        },
        'recovery_ratio_deformation_per_cycle': {
            'ylabel': 'Recovery Ratio (Deformation-Normalized) (%)',
            'title_bar': 'Recovery Ratio (Deformation-Normalized) per Cycle - Comparison',
            'title_xy': 'Recovery Ratio (Deformation-Normalized) Evolution Across Cycles'
        },
        'deformation_ratio_per_cycle': {
            'ylabel': 'Deformation Ratio (%)',
            'title_bar': 'Deformation Ratio per Cycle - Comparison',
            'title_xy': 'Deformation Ratio Evolution Across Cycles'
        }
    }
    
    saved_plots = {}
    
    # Determine maximum number of cycles across all samples
    max_cycles = 0
    for sample_type, results in all_results.items():
        if 'cycle_counts' in results:
            max_cycles = max(max_cycles, results['cycle_counts'])
    
    if max_cycles == 0:
        if verbose:
            print("⚠️  No cycle data found in results")
        return {}
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"CREATING COMPARISON PLOTS")
        print(f"{'='*70}")
        print(f"Maximum cycles: {max_cycles}")
        print(f"Sample types: {list(all_results.keys())}")
    
    # Create X labels for bar plot
    x_labels = [f'Cycle {i+1}' for i in range(max_cycles)]
    
    # Process each metric
    for metric_key, metric_info in metrics_config.items():
        if verbose:
            print(f"\nProcessing metric: {metric_key}")
        
        # Prepare data structures
        y_data_bar = {}  # For bar plot: {sample: {'value': array}}
        x_data_xy = {}   # For XY plot: {sample: [1, 2, 3, ...]}
        y_data_xy = {}   # For XY plot: {sample: array}
        y_std_xy = {}    # For XY plot: {sample: std_array}
        
        has_std_data = False
        
        for sample_type, results in all_results.items():
            # Check if metric exists in results
            if metric_key not in results:
                if verbose:
                    print(f"  ⚠️  {metric_key} not found for {sample_type}, skipping")
                continue
            
            metric_data = results[metric_key]
            n_cycles = len(metric_data)
            
            # Prepare data for bar plot
            y_data_bar[sample_type] = {'value': metric_data}
            
            # Prepare data for XY plot
            x_data_xy[sample_type] = np.arange(1, n_cycles + 1)
            y_data_xy[sample_type] = metric_data
            
            # Check for std data
            std_key = f"{metric_key}_std"
            if std_key in results and results[std_key] is not None:
                y_std_xy[sample_type] = results[std_key]
                has_std_data = True
        
        if not y_data_bar:
            if verbose:
                print(f"  ⚠️  No data available for {metric_key}, skipping plots")
            continue
        
        saved_plots[metric_key] = {}
        
        # Check if this is single cycle data (max_cycles == 1)
        is_single_cycle = max_cycles == 1
        
        if is_single_cycle:
            # For single cycle data, create simple bar plot and scatter plot
            if verbose:
                print(f"  Detected single cycle data, using simplified plotting")
            
            # Prepare data for single cycle plots
            sample_types = list(y_data_bar.keys())
            values = np.array([y_data_bar[sample]['value'][0] for sample in sample_types])
            colors = [sample_colors[sample] for sample in sample_types]
            
            # Get std values if available
            std_values = None
            std_key = f"{metric_key}_std"
            if any(std_key in results and results[std_key] is not None for results in all_results.values()):
                std_values = np.array([
                    results[std_key][0] if std_key in results and results[std_key] is not None else 0
                    for sample, results in [(s, all_results[s]) for s in sample_types]
                ])
            
            # Create Bar Plot (Linear Y-axis)
            if verbose:
                print(f"  Creating bar plot (linear)...")
            
            try:
                fig_bar = _create_bar_plot(
                    sample_types=sample_types,
                    values=values,
                    std_values=std_values,
                    colors=colors,
                    ylabel=metric_info['ylabel'],
                    title_prefix=metric_info['title_bar'],
                    value_format='.2f',
                    figsize=(12, 8),
                    log_scale=False,
                    plot_style=plot_style,
                    orientation='vertical',
                    show_value_labels=True
                )
                
                # Save bar plot
                bar_filename = f"{metric_key}_bar_comparison.{plot_format}"
                bar_path = output_folder / bar_filename
                fig_bar.savefig(bar_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_bar)
                saved_plots[metric_key]['bar'] = bar_path
                
                if verbose:
                    print(f"    ✓ Saved bar plot: {bar_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating bar plot: {e}")
            
            # Create Bar Plot (Log Y-axis)
            if verbose:
                print(f"  Creating bar plot (log)...")
            
            try:
                fig_bar_log = _create_bar_plot(
                    sample_types=sample_types,
                    values=values,
                    std_values=std_values,
                    colors=colors,
                    ylabel=metric_info['ylabel'],
                    title_prefix=metric_info['title_bar'],
                    value_format='.2f',
                    figsize=(12, 8),
                    log_scale=True,
                    plot_style=plot_style,
                    orientation='vertical',
                    show_value_labels=True
                )
                
                # Save bar plot log
                bar_log_filename = f"{metric_key}_bar_comparison_log.{plot_format}"
                bar_log_path = output_folder / bar_log_filename
                fig_bar_log.savefig(bar_log_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_bar_log)
                saved_plots[metric_key]['bar_log'] = bar_log_path
                
                if verbose:
                    print(f"    ✓ Saved bar plot (log): {bar_log_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating bar plot (log): {e}")
            '''
            # Create XY Scatter Plot (Linear Y-axis)
            if verbose:
                print(f"  Creating XY scatter plot (linear)...")
            
            try:
                # For scatter plot, use sample index as x-coordinate
                x_data_scatter = {sample: np.array([i]) for i, sample in enumerate(sample_types)}
                y_data_scatter = {sample: np.array([y_data_xy[sample][0]]) for sample in sample_types}
                y_std_scatter = {sample: np.array([y_std_xy[sample][0]]) for sample in y_std_xy.keys()} if y_std_xy else None
                
                fig_xy = _plot_XY_data(
                    x_data_dict=x_data_scatter,
                    y_data_dict=y_data_scatter,
                    sample_colors=sample_colors,
                    xlabel='Sample',
                    ylabel=metric_info['ylabel'],
                    title=metric_info['title_xy'],
                    figsize=(12, 8),
                    x_log_scale=False,
                    y_log_scale=False,
                    plot_style=plot_style,
                    y_std_dict=y_std_scatter
                )
                
                # Customize x-axis to show sample names
                ax = fig_xy.gca()
                ax.set_xticks(range(len(sample_types)))
                ax.set_xticklabels(sample_types, rotation=45, ha='right')
                
                # Save XY plot
                xy_filename = f"{metric_key}_xy_evolution.{plot_format}"
                xy_path = output_folder / xy_filename
                fig_xy.savefig(xy_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_xy)
                saved_plots[metric_key]['xy'] = xy_path
                
                if verbose:
                    print(f"    ✓ Saved XY plot: {xy_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating XY plot: {e}")
            
            # Create XY Scatter Plot (Log Y-axis)
            if verbose:
                print(f"  Creating XY scatter plot (log)...")
            
            try:
                fig_xy_log = _plot_XY_data(
                    x_data_dict=x_data_scatter,
                    y_data_dict=y_data_scatter,
                    sample_colors=sample_colors,
                    xlabel='Sample',
                    ylabel=metric_info['ylabel'],
                    title=metric_info['title_xy'] + ' (Log Scale)',
                    figsize=(12, 8),
                    x_log_scale=False,
                    y_log_scale=True,
                    plot_style=plot_style,
                    y_std_dict=y_std_scatter
                )
                
                # Customize x-axis to show sample names
                ax = fig_xy_log.gca()
                ax.set_xticks(range(len(sample_types)))
                ax.set_xticklabels(sample_types, rotation=45, ha='right')
                
                # Save XY plot log
                xy_log_filename = f"{metric_key}_xy_evolution_log.{plot_format}"
                xy_log_path = output_folder / xy_log_filename
                fig_xy_log.savefig(xy_log_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_xy_log)
                saved_plots[metric_key]['xy_log'] = xy_log_path
                
                if verbose:
                    print(f"    ✓ Saved XY plot (log): {xy_log_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating XY plot (log): {e}")
            '''
        else:
            # Multi-cycle plotting logic (existing code)
            # Create Bar Plot (Linear Y-axis)
            if verbose:
                print(f"  Creating bar plot (linear)...")
            
            try:
                fig_bar = combined_normalized_bar_plot_with_reference(
                    x_data_dict=x_labels,
                    y_data_dict=y_data_bar,
                    sample_colors=sample_colors,
                    xlabel='Cycle Number',
                    ylabel=metric_info['ylabel'],
                    title=metric_info['title_bar'],
                    figsize=(14, 8),
                    log_scale=False,
                    plot_style=plot_style,
                    add_reference_plot=False
                )
                
                # Save bar plot
                bar_filename = f"{metric_key}_bar_comparison.{plot_format}"
                bar_path = output_folder / bar_filename
                fig_bar.savefig(bar_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_bar)
                saved_plots[metric_key]['bar'] = bar_path
                
                if verbose:
                    print(f"    ✓ Saved bar plot: {bar_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating bar plot: {e}")
            
            # Create Bar Plot (Log Y-axis)
            if verbose:
                print(f"  Creating bar plot (log)...")
            
            try:
                fig_bar_log = combined_normalized_bar_plot_with_reference(
                    x_data_dict=x_labels,
                    y_data_dict=y_data_bar,
                    sample_colors=sample_colors,
                    xlabel='Cycle Number',
                    ylabel=metric_info['ylabel'],
                    title=metric_info['title_bar'] + ' (Log Scale)',
                    figsize=(14, 8),
                    log_scale=True,
                    plot_style=plot_style,
                    add_reference_plot=False
                )
                
                # Save bar plot log
                bar_log_filename = f"{metric_key}_bar_comparison_log.{plot_format}"
                bar_log_path = output_folder / bar_log_filename
                fig_bar_log.savefig(bar_log_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_bar_log)
                saved_plots[metric_key]['bar_log'] = bar_log_path
                
                if verbose:
                    print(f"    ✓ Saved bar plot (log): {bar_log_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating bar plot (log): {e}")
            
            # Create XY Scatter Plot (Linear Y-axis)
            if verbose:
                print(f"  Creating XY scatter plot (linear)...")
            
            try:
                # Create markers dict - all samples use square marker
                markers = {sample: 's' for sample in y_data_xy.keys()}
                
                fig_xy = create_comparative_XY_plot(
                    trajectory_data={s: {} for s in y_data_xy.keys()},  # Dummy trajectory data
                    sample_colors=sample_colors,
                    plot_style=plot_style,
                    x_data_func=x_data_xy,  # Now accepts dict directly
                    y_data_func=y_data_xy,  # Now accepts dict directly
                    y_std_func=y_std_xy if has_std_data else None,  # Pass std if available
                    title=metric_info['title_xy'],
                    x_label='Cycle Number',
                    y_label=metric_info['ylabel'],
                    log_x=False,
                    log_y=False,
                    connect_points=True,
                    markers=markers,
                    marker_size=200,
                    figsize=(12, 8)
                )
                
                # Save XY plot
                xy_filename = f"{metric_key}_xy_evolution.{plot_format}"
                xy_path = output_folder / xy_filename
                fig_xy.savefig(xy_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_xy)
                saved_plots[metric_key]['xy'] = xy_path
                
                if verbose:
                    print(f"    ✓ Saved XY plot: {xy_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating XY plot: {e}")
            
            # Create XY Scatter Plot (Log Y-axis)
            if verbose:
                print(f"  Creating XY scatter plot (log)...")
            
            try:
                # Create markers dict - all samples use square marker
                markers = {sample: 's' for sample in y_data_xy.keys()}
                
                fig_xy_log = create_comparative_XY_plot(
                    trajectory_data={s: {} for s in y_data_xy.keys()},  # Dummy trajectory data
                    sample_colors=sample_colors,
                    plot_style=plot_style,
                    x_data_func=x_data_xy,  # Now accepts dict directly
                    y_data_func=y_data_xy,  # Now accepts dict directly
                    y_std_func=y_std_xy if has_std_data else None,  # Pass std if available
                    title=metric_info['title_xy'] + ' (Log Scale)',
                    x_label='Cycle Number',
                    y_label=metric_info['ylabel'],
                    log_x=False,
                    log_y=True,
                    connect_points=True,
                    markers=markers,
                    marker_size=200,
                    figsize=(12, 8)
                )
                
                # Save XY plot log
                xy_log_filename = f"{metric_key}_xy_evolution_log.{plot_format}"
                xy_log_path = output_folder / xy_log_filename
                fig_xy_log.savefig(xy_log_path, dpi=plot_dpi, bbox_inches='tight')
                plt.close(fig_xy_log)
                saved_plots[metric_key]['xy_log'] = xy_log_path
                
                if verbose:
                    print(f"    ✓ Saved XY plot (log): {xy_log_filename}")
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error creating XY plot (log): {e}")
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"PLOT CREATION COMPLETE")
        print(f"{'='*70}")
        total_plots = sum(len(v) for v in saved_plots.values())
        print(f"Total plots created: {total_plots}")
    
    return saved_plots


def run_multicycle_analysis(
    config_path: Path,
    verbose: bool = False
) -> Dict:
    """
    Run multicycle analysis on MultiCycles test data.
    If no multicycle data is available, extract first cycle data from single cycle tests.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Dictionary containing multicycle analysis results
    """
    config_file = Path(config_path)
    if config_file.is_dir():
        config_file = config_file / 'analysis_config.json'

    # Load analysis_config file
    config = load_json(config_file)
    

    # Get multicycle tests data
    try:
        multicycle_tests = GetData(config_file,'MultiCycles',organize_by_sample=True)
    except FileNotFoundError:
        multicycle_tests = {}
        if verbose:
            print("  No MultiCycles test folder found, will process single cycle tests")
    
    # Get plot style and sample types
    plot_style = get_plot_style(config_file)
    all_sample_types = GetSampleTypes(config_file)
    multicycle_sample_types = [st for st in all_sample_types if st in multicycle_tests]
    
    if verbose:
        print(f"\nAnalyzing multicycle data for {len(multicycle_sample_types)} sample types with MultiCycle tests")
        if multicycle_sample_types:
            print(f"MultiCycle sample types: {multicycle_sample_types}")
    
    # Check if we need to process single cycle tests for remaining sample types
    remaining_sample_types = [st for st in all_sample_types if st not in multicycle_sample_types]
    single_cycle_results = {}
    
    if remaining_sample_types:
        if verbose:
            print(f"\nExtracting first cycle data from single cycle tests for {len(remaining_sample_types)} sample types")
            print(f"Remaining sample types: {remaining_sample_types}")
        
        # Try to get single cycle tests (prefer 'Cycle' over 'Breakage')
        cycle_tests = GetData(config_file, 'Cycle', organize_by_sample=True)
        breakage_tests = GetData(config_file, 'Breakage', organize_by_sample=True)
        
        for sample_type in remaining_sample_types:
            # Check if sample has cycle or breakage tests
            has_cycle_tests = sample_type in cycle_tests and cycle_tests[sample_type]
            has_breakage_tests = sample_type in breakage_tests and breakage_tests[sample_type]
            
            if has_cycle_tests:
                test_data = cycle_tests[sample_type]
                test_type = 'Cycle'
            elif has_breakage_tests:
                test_data = breakage_tests[sample_type]
                test_type = 'Breakage'
            else:
                if verbose:
                    print(f"  ⚠️  No single cycle tests found for {sample_type}")
                continue
            
            if verbose:
                print(f"  Processing {sample_type} using {test_type} tests ({len(test_data)} tests)")
            
            # Process each test as a single cycle
            sample_results = {}
            for file_path, df in test_data:
                try:
                    if verbose:
                        print(f"    Processing {file_path.name}")
                    
                    # For single cycle tests, treat the entire test as one cycle
                    result = analyze_single_cycle_as_multicycle(df, sample_type, config, verbose=verbose)
                    sample_results[file_path.name] = result
                    
                except Exception as e:
                    if verbose:
                        print(f"      ❌ Error processing {file_path.name}: {e}")
                    continue
            
            if sample_results:
                # Compute mean and std across multiple tests
                if len(sample_results) == 1:
                    single_cycle_results[sample_type] = list(sample_results.values())[0]
                else:
                    single_cycle_results[sample_type] = compute_average_and_std(sample_results)
                
                if verbose:
                    print(f"  ✓ Processed {len(sample_results)} {test_type} tests for {sample_type}")
    
    # Combine results
    sample_types = multicycle_sample_types + list(single_cycle_results.keys())
    
    if not sample_types:
        if verbose:
            print("\n❌ No multicycle or single cycle data found for any sample types")
        return {
            'status': 'error',
            'message': 'No sample types with cycle data found'
        }
    
    # Get output folders (creates all subfolders: plots and diagnostic_plots)
    output_paths = get_analysis_output_folder(config_file, 'energy_and_recovery', 'multicycle_analysis')
    plots_folder = output_paths['plots']
    diagnostic_folder = output_paths['diagnostic_plots']
    
    # Get Sample metadata
    sample_metadata_path = Path(config.get('sample_metadata_path', None))
    
    # Get sample colors once
    sample_colors_list = [GetSampleTypeRepresentativeColor(sample_metadata_path, st) for st in sample_types]
    sample_colors_dict = dict(zip(sample_types, sample_colors_list))
    
    # Get plot format and DPI
    plot_format = plot_style.get('format', 'png')
    plot_dpi = plot_style.get('dpi', 300)
    
    # Collect results for all sample types
    all_results = {}

    # Add multicycle results
    for sample_type in multicycle_sample_types:
        if verbose:
            print(f"\n{'-'*70}")
            print(f"Processing multicycle data: {sample_type}")

        try:
            results = analyze_sample_type(
                config,
                sample_type,
                multicycle_tests,
                verbose
            )
            all_results[sample_type] = results
            
            if verbose:
                print(f"  ✓ Analysis complete for {sample_type}")
                print(f"    Cycles processed: {results.get('cycle_counts', 0)}")
        except Exception as e:
            if verbose:
                print(f"  ❌ Error analyzing {sample_type}: {e}")
            continue
    
    # Add single cycle results
    for sample_type, results in single_cycle_results.items():
        all_results[sample_type] = results
        if verbose:
            print(f"  ✓ Added single cycle analysis for {sample_type}")
            print(f"    First cycle data extracted from single cycle tests")
    
    if not all_results:
        if verbose:
            print("\n❌ No results to plot")
        return {
            'status': 'error',
            'message': 'No sample types successfully analyzed'
        }
    
    # Create comparison plots
    if verbose:
        print(f"\n{'='*70}")
        print("CREATING COMPARISON PLOTS")
        print(f"{'='*70}")
    
    saved_plots = create_multicycle_comparison_plots(
        all_results=all_results,
        sample_colors=sample_colors_dict,
        plot_style=plot_style,
        output_folder=plots_folder,
        plot_format=plot_format,
        plot_dpi=plot_dpi,
        verbose=verbose
    )
    
    # ========================================================================
    # Save results to JSON file
    # ========================================================================
    
    # Build results dictionary
    results_to_save = {
        'analysis_type': 'multicycle_analysis',
        'test_type': 'MultiCycles',
        'sample_types_analyzed': list(all_results.keys()),
        'total_tests': len(all_results),
        'sample_results': {},
        'plots_created': {}
    }
    
    # Add plot paths
    for metric_key, plot_paths in saved_plots.items():
        for plot_type, plot_path in plot_paths.items():
            plot_name = f"{metric_key}_{plot_type}"
            results_to_save['plots_created'][plot_name] = str(plot_path)
    
    # Add sample-specific results (basic info only)
    for sample_type, results in all_results.items():
        sample_results_summary = {
            'cycle_counts': results.get('cycle_counts', 0)
        }
        
        # Add all metric arrays (converted to lists for JSON)
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                sample_results_summary[key] = value.tolist()
            elif key != 'cycle_counts':  # Already added
                sample_results_summary[key] = value
        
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
    # Save multicycle features to sample_metadata.json
    # ========================================================================
    
    if verbose:
        print("\nSaving multicycle features to sample_metadata.json...")
    
    # Consolidate all multicycle metrics for each sample type
    # Save the complete arrays per cycle
    multicycle_features = {}
    
    metrics_to_save = [
        'SEA_dissipation_per_cycle',
        'ED_dissipation_per_cycle',
        'sdc_per_cycle',
        'secant_modulus_per_cycle',
        'recovery_ratio_per_cycle',
        'recovery_ratio_deformation_per_cycle',
        'deformation_ratio_per_cycle'
    ]
    
    for sample_type, results in all_results.items():
        multicycle_features[sample_type] = {}
        
        # Add cycle count
        multicycle_features[sample_type]['cycle_counts'] = results.get('cycle_counts', 0)
        
        # Add each metric array and its std if available
        for metric_key in metrics_to_save:
            if metric_key in results:
                # Save the metric array
                multicycle_features[sample_type][metric_key] = results[metric_key].tolist()
                
                # Save std array if available
                std_key = f"{metric_key}_std"
                if std_key in results and results[std_key] is not None:
                    multicycle_features[sample_type][std_key] = results[std_key].tolist()
    
    # Save to sample_metadata.json under 'multicycle_analysis_results' property
    AddSampleMetadataProperty(
        sample_metadata_path,
        'multicycle_analysis_results',
        multicycle_features,
        overwrite=True
    )
    
    if verbose:
        print(f"✓ Multicycle features saved to sample_metadata.json")
        print(f"  Property: 'multicycle_analysis_results'")
        print(f"  Metrics saved: {metrics_to_save}")
        print(f"  Samples processed: {list(multicycle_features.keys())}")
    
    # Prepare final results
    results = {
        'status': 'success',
        'sample_results': all_results,
        'plots': saved_plots,
        'output_folder': str(plots_folder),
        'results_path': str(results_path)
    }
    
    if verbose:
        print(f"\n{'='*70}")
        print("✓ MULTICYCLE ANALYSIS COMPLETE")
        print(f"{'='*70}")
        print(f"  Output folder: {plots_folder}")
        print(f"  Results file: {results_path}")
        print(f"  Plots created: {sum(len(v) for v in saved_plots.values())}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run multicycle analysis'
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
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    
    if not config_path.exists():
        print(f"❌ Error: Configuration path not found: {config_path}")
        sys.exit(1)
    
    results = run_multicycle_analysis(config_path, verbose=args.verbose)
    
    print("\n✓ Multicycle analysis complete")
