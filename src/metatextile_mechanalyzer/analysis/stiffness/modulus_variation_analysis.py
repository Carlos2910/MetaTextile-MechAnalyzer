"""
Modulus Variation Analysis
====================================

This module computes tangent modulus evolution along stress-strain curves
and extracts key mechanical features including:

- Raw strategy: Iterative window-based tangent modulus computation
- Filtered strategy: Polynomial-smoothed tangent modulus computation
- Yield point detection (0.2% offset method)
- Plateau region identification
- Jamming strain detection
- Densification modulus extraction

The analysis generates:
1. Diagnostic plots showing tangent modulus slopes overlaid on stress-strain curves
2. Comparison plots between raw and filtered methods
3. Diagnostic files with deviation metrics
4. Updated sample_metadata.json with extracted features
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json  # Needed for custom numpy serialization

from metatextile_mechanalyzer.core.json_utils import load_json, save_analysis_results
from metatextile_mechanalyzer.core.sample_metadata import (
    GetSampleMetadata,
    AddSampleMetadataProperty,
    GetSampleTypeRepresentativeColor
)

# Analysis utilities
from metatextile_mechanalyzer.analysis.utils.config_utils import (
    GetSampleTypes,
    GetData,
    get_plot_style
)
from metatextile_mechanalyzer.analysis.utils.modulus_utils import (
    compute_tangent_modulus_raw,
    compute_tangent_modulus_filtered,
    compare_tangent_modulus_strategies
)
from metatextile_mechanalyzer.analysis.utils.curve_analysis import (
    sample_curve,
    detect_yield_point,
    _detect_braided_regimes_data,
    compute_stress_from_force
)
from metatextile_mechanalyzer.analysis.utils.diagnostic_plots_utils import (
    create_yield_point_diagnostic_plot,
    create_diagnostic_plot_tangent_slopes,
    create_diagnostic_plot_comparison,
    create_diagnostic_plot_regime_features
)
from metatextile_mechanalyzer.analysis.utils.plot_utils import (
    _plot_normalized_with_reference,
    plot_traffic_light_regime_bars,
    create_statistical_plots
)
from metatextile_mechanalyzer.analysis.utils.output_utils import (
    get_analysis_output_folder
)


def calculate_test_effective_modulus(
    strain: np.ndarray,
    stress: np.ndarray,
    em_start: float,
    em_end: float
) -> float:
    """
    Calculate the effective modulus for a specific test using the ROI margins.
    
    This calculates the modulus from the test's own stress-strain data within
    the em_start and em_end margins, rather than using the mean value from
    sample_metadata.json.
    
    Parameters
    ----------
    strain : np.ndarray
        Strain array for the test
    stress : np.ndarray
        Stress array for the test
    em_start : float
        Starting strain margin for effective modulus ROI
    em_end : float
        Ending strain margin for effective modulus ROI
    
    Returns
    -------
    effective_modulus : float
        Calculated effective modulus for this test (MPa)
    """
    # Find indices within the ROI
    roi_mask = (strain >= em_start) & (strain <= em_end)
    
    if not np.any(roi_mask):
        raise ValueError(f"No data points found in ROI [{em_start}, {em_end}]")
    
    strain_roi = strain[roi_mask]
    stress_roi = stress[roi_mask]
    
    # Linear fit to get the slope (effective modulus)
    # stress = E * strain + intercept
    coeffs = np.polyfit(strain_roi, stress_roi, 1)
    effective_modulus = coeffs[0]  # Slope
    
    return effective_modulus

import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt

def extract_main_tangent_moduli(
    strain: np.ndarray,
    stress: np.ndarray,
    modulus: np.ndarray,
    effective_modulus: float,
    em_start: float,
    sample_type: str,
    test_name: str,
    fabrication_type: str,
    diagnostic_folder: Path,
    full_strain: Optional[np.ndarray] = None,
    full_stress: Optional[np.ndarray] = None,
    plot_format: str = 'png',
    plot_dpi: int = 300
) -> Dict[str, float]:
    """
    Extract main tangent moduli using Stiffness Threshold logic for Braided textiles.
    
    Logic:
    1. Yield Point: 0.2% Offset (Hybrid/Master Grid method).
    2. Plateau Start: When stiffness drops below 10% of Effective Modulus.
    3. Jamming Strain: When stiffness recovers above 100% of Effective Modulus.
    4. Moduli: Extracted at specific points (Mid-Plateau, 80% Densification).
    5. Resolution: All final strains are mapped to the full_strain grid.
    """
    
    # --- 1. PREPARE DATA REFERENCES ---
    # Ensure we have valid arrays for plotting and transformation
    has_full_data = (full_strain is not None) and (full_stress is not None)
    plot_strain = full_strain if has_full_data else strain
    plot_stress = full_stress if has_full_data else stress
    
    # This is the grid we will "snap" our findings to (Full or Sampled)
    ref_strain_for_mapping = full_strain if has_full_data else strain

    # --- 2. YIELD POINT DETECTION ---
    strain_yield, stress_yield, _ = detect_yield_point(
        strain, stress, 
        effective_modulus=effective_modulus,
        em_start=em_start,
        full_strain=full_strain,
        full_stress=full_stress,
        offset=0.002
    )

    # Immediate Yield Plot
    output_path_stem = diagnostic_folder / f'{sample_type}_{test_name}_yield_point'
    yield_plot_path = create_yield_point_diagnostic_plot(
        plot_strain, plot_stress,
        strain_yield, stress_yield,
        effective_modulus, em_start,
        sample_type=sample_type,
        test_name=test_name,
        output_path=output_path_stem,
        plot_format=plot_format,
        plot_dpi=plot_dpi
    )
    
    results = {
        'yield_stress': float(stress_yield),
        'yield_strain': float(strain_yield),
        # Interpolate yield modulus using the standard strain array
        'yield_modulus': float(np.interp(strain_yield, strain, modulus))
    }

    # --- 3. REGIME DETECTION AND METRICS ONTENTION ---
    if fabrication_type.lower() == "braided":
        # Strategy: Stiffness Threshold (<10% drop, >100% recovery)
        results_ = _detect_braided_regimes_data(
            strain, stress, modulus, strain_yield, effective_modulus, full_strain,
            diagnostic_folder=diagnostic_folder,
            sample_type=sample_type,
            test_name=test_name
        )
    else:
        ultimate_strength_strain = full_strain[np.argmax(full_stress)] if has_full_data else strain[np.argmax(stress)]
        results_ = {'ultimate_strength_strain': float(ultimate_strength_strain), 'jamming_strain': float(ultimate_strength_strain)}
    
    #print(results)
    results.update(results_)
    # --- 6. DIAGNOSTIC PLOT (MAIN FEATURES) ---
    create_diagnostic_plot_regime_features(
        strain=plot_strain,
        stress=plot_stress,
        features=results,
        effective_modulus=effective_modulus,
        sample_type=sample_type,
        test_name=test_name,
        strategy=fabrication_type,
        output_folder=diagnostic_folder,
        plot_format=plot_format,
        plot_dpi=plot_dpi
    )

    return results


def _load_analysis_configuration(config_path: Path, verbose: bool = False) -> Tuple[Dict, Dict, Dict, Path]:
    """
    Load all configuration files needed for modulus variation analysis.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    verbose : bool
        Print progress
    
    Returns
    -------
    config : dict
        Main analysis configuration
    material_props : dict or None
        Material properties dictionary
    roi_config : dict
        ROI configuration with boundaries
    sample_metadata_path : Path
        Path to sample_metadata.json
    """
    # Resolve config path
    if config_path.is_dir():
        config_file = config_path / 'analysis_config.json'
    else:
        config_file = config_path
    
    # Load main configuration
    config = load_json(config_file)
    sample_metadata_path = Path(config['sample_metadata_path'])
    
    # Load material properties
    material_config_path = Path(config.get('material_config_path', 'configs/material_properties.json'))
    if material_config_path.exists():
        material_props = load_json(material_config_path)
        if verbose:
            print(f"  ✓ Material properties loaded from {material_config_path}")
    else:
        material_props = None
        if verbose:
            print(f"  ⚠ Material properties not found at {material_config_path}")
    
    # Load ROI config
    roi_config_path = sample_metadata_path.parent / 'roi_config.json'
    if not roi_config_path.exists():
        raise FileNotFoundError(f"ROI config not found at: {roi_config_path}")
    roi_config = load_json(roi_config_path)
    
    return config, material_props, roi_config, sample_metadata_path


def _process_single_test(
    file_path: Path,
    df: pd.DataFrame,
    sample_type: str,
    metadata: Dict,
    em_start: float,
    em_end: float,
    diagnostic_folder: Path,
    n_samples: int,
    window_fraction: float,
    n_iterations: int,
    poly_degree: int,
    plot_style: Dict,
    verbose: bool = False,
    debug: bool = True
) -> Dict:
    """
    Process a single test: compute tangent modulus and extract features.
    
    Parameters
    ----------
    file_path : Path
        Path to test data file
    df : pd.DataFrame
        Test data (strain and force)
    sample_type : str
        Sample type identifier
    metadata : dict
        Sample metadata (effective_modulus, equivalent_area, fabrication_type)
    em_start : float
        EM ROI start strain
    em_end : float
        EM ROI end strain
    diagnostic_folder : Path
        Output folder for diagnostic plots
    n_samples : int
        Number of tangent modulus points
    window_fraction : float
        Window fraction for raw strategy
    n_iterations : int
        Iterations for raw strategy
    poly_degree : int
        Polynomial degree for filtered strategy
    plot_style : dict
        Plot style configuration
    verbose : bool
        Print progress
    debug : bool
        Create debug/comparison plots
    
    Returns
    -------
    test_result : dict
        Results for this test
    """
    test_name = file_path.stem
    effective_modulus = metadata['effective_modulus']
    equivalent_area = metadata['equivalent_area']
    fabrication_type = metadata['fabrication_type']
    # Use diagnostic plot settings for diagnostic plots
    plot_format = plot_style['diagnostic_format']
    plot_dpi = plot_style['diagnostic_dpi']
    
    if verbose:
        print(f"  Test: {test_name}")
    
    # Extract data
    strain = df['(mm/mm)'].values
    force = df['(N normalized)'].values
    stress = compute_stress_from_force(force, equivalent_area)
    
    # Compute ultimate strength
    ultimate_strength = np.max(stress)
    
    # Sample the curve
    sampled_strain, sampled_stress, sampling_indices = sample_curve(
        strain, stress, n_samples=n_samples
    )
    
    # Compute tangent modulus - filtered strategy
    modulus = compute_tangent_modulus_filtered(
        sampled_strain, sampled_stress,
        strain, stress,
        poly_degree=poly_degree
    )
    
    # Create filtered diagnostic plot
    create_diagnostic_plot_tangent_slopes(
        strain, stress, sampled_strain, modulus, None,
        sample_type, test_name, 'filtered', diagnostic_folder, window_fraction,
        plot_format=plot_format, plot_dpi=plot_dpi
    )
    
    # Debug plots
    comparison = {}
    if debug:
        modulus_raw, modulus_std_raw = compute_tangent_modulus_raw(
            sampled_strain, sampled_stress,
            strain, stress,
            n_iterations=n_iterations
        )
        comparison = compare_tangent_modulus_strategies(
            sampled_strain, modulus_raw,
            sampled_strain, modulus
        )
        create_diagnostic_plot_tangent_slopes(
            strain, stress, sampled_strain, modulus_raw, modulus_std_raw,
            sample_type, test_name, 'raw', diagnostic_folder, window_fraction,
            plot_format=plot_format, plot_dpi=plot_dpi
        )
        create_diagnostic_plot_comparison(
            sampled_strain, modulus_raw,
            sampled_strain, modulus,
            sample_type, test_name, diagnostic_folder,
            plot_format=plot_format, plot_dpi=plot_dpi
        )
        if verbose:
            print(f"    Ultimate strength: {ultimate_strength:.2f} MPa")
            print(f"    Correlation: {comparison['correlation']:.3f}")
            print(f"    RMSE: {comparison['rmse']:.2f} MPa")
    
    # Calculate test-specific effective modulus
    test_effective_modulus = calculate_test_effective_modulus(
        strain, stress, em_start, em_end
    )
    if verbose:
        print(f"    Test Effective Modulus: {test_effective_modulus:.2f} MPa")
    
    # Extract main features
    features = extract_main_tangent_moduli(
        sampled_strain, sampled_stress, modulus,
        test_effective_modulus, em_start,
        sample_type=sample_type,
        test_name=test_name,
        fabrication_type=fabrication_type,
        diagnostic_folder=diagnostic_folder,
        full_strain=strain,
        full_stress=stress,
        plot_format=plot_format,
        plot_dpi=plot_dpi
    )
    features['effective_modulus'] = float(test_effective_modulus)
    
    # Build result
    test_result = {
        'test_name': test_name,
        'ultimate_strength': float(ultimate_strength),
        'n_data_points_original': len(strain),
        'n_data_points_sampled': len(sampled_strain),
        'features': features,
        'comparison': comparison,
        'modulus_data': {
            'sampled_strain': sampled_strain,
            'modulus_filtered': modulus
        }
    }
    
    return test_result


def _prepare_scientific_plot_data(
    all_results: Dict,
    metadata_updates: Dict,
    scientific_plot_data: Dict,
    sample_types: List[str]
) -> Tuple[Dict, Dict, Dict, Dict, List, Dict]:
    """
    Aggregate data from all tests for scientific plots.
    
    Parameters
    ----------
    all_results : dict
        Per-test results for all sample types
    metadata_updates : dict
        Aggregated features per sample type
    scientific_plot_data : dict
        Collected strain/modulus arrays and normalization data
    sample_types : list
        List of all sample types (in order from representative_color_mapping)
    
    Returns
    -------
    strain_data_dict : dict
        {sample_type: representative_strain_array} in order
    modulus_data_dict : dict
        {sample_type: representative_modulus_array} in order
    modulus_norm_eff_dict : dict
        {sample_type: modulus normalized by effective modulus} in order
    modulus_norm_solid_dict : dict
        {sample_type: modulus normalized by solid material modulus} in order
    samples_with_data : list
        Sample types that have data (in order from representative_color_mapping)
    aggregate_stats : dict
        Statistical data (jamming, yield, densif_modulus, etc.) in order
    """
    # Initialize dictionaries to preserve order
    strain_data_dict = {}
    modulus_data_dict = {}
    modulus_norm_eff_dict = {}
    modulus_norm_solid_dict = {}
    
    jamming_strains = []
    jamming_std = []
    yield_strains = []
    yield_std = []
    densif_moduli = []
    effective_moduli = []
    max_strains = {}
    regime_boundaries = {}
    
    samples_with_data = []
    
    # Iterate in the order specified by sample_types to maintain order
    for sample_type in sample_types:
        if sample_type not in all_results or len(all_results[sample_type]) == 0:
            continue
        
        samples_with_data.append(sample_type)
        
        # Get aggregate features
        agg_features = metadata_updates[sample_type]['modulus_features']
        effective_modulus = scientific_plot_data['effective_moduli'][sample_type]
        material_elastic_modulus_solid = scientific_plot_data['material_moduli'][sample_type]
        
        # Get modulus arrays
        strain_arrays = scientific_plot_data['strain_arrays'][sample_type]
        modulus_arrays = scientific_plot_data['modulus_arrays'][sample_type]
        
        # Use first test as representative
        if len(strain_arrays) > 0:
            representative_strain = strain_arrays[0]
            representative_modulus = modulus_arrays[0]
            
            strain_data_dict[sample_type] = representative_strain
            modulus_data_dict[sample_type] = representative_modulus
            modulus_norm_eff_dict[sample_type] = representative_modulus / effective_modulus
            
            if material_elastic_modulus_solid is not None and material_elastic_modulus_solid > 0:
                modulus_norm_solid_dict[sample_type] = representative_modulus / material_elastic_modulus_solid
        
        # Collect statistical data
        jamming_strains.append(agg_features.get('jamming_strain', agg_features.get('ultimate_strength_strain', 0.0)))
        jamming_std.append(agg_features.get('jamming_strain_std', 0.0))
        yield_strains.append(agg_features['yield_strain'])
        yield_std.append(agg_features.get('yield_strain_std', 0.0))
        densif_moduli.append(agg_features.get('densification_modulus', 0.0))
        effective_moduli.append(effective_modulus)
        
        # Get regime boundaries
        max_strain_val = float(np.max(representative_strain)) if len(strain_arrays) > 0 else agg_features.get('plateau_end_strain', 0.5)
        max_strains[sample_type] = max_strain_val
        
        # Check if it's a lattice
        fabrication_type = agg_features.get('fabrication_type', '').lower()
        is_lattice = fabrication_type == 'lattice' or 'lattice' in fabrication_type
        
        if is_lattice:
            # For lattices: green until yield, yellow until ultimate strength
            regime_boundaries[sample_type] = {
                'plateau_start': agg_features['yield_strain'],
                'jamming': agg_features.get('ultimate_strength_strain', max_strain_val),
                'max': max_strain_val
            }
        else:
            # For woven: standard regime boundaries
            regime_boundaries[sample_type] = {
                'plateau_start': agg_features.get('plateau_start_strain', 0.0),
                'jamming': agg_features.get('jamming_strain', agg_features.get('ultimate_strength_strain', max_strain_val)),
                'max': max_strain_val
            }
    
    aggregate_stats = {
        'jamming_strains': np.array(jamming_strains),
        'jamming_std': np.array(jamming_std),
        'yield_strains': np.array(yield_strains),
        'yield_std': np.array(yield_std),
        'densif_moduli': np.array(densif_moduli),
        'effective_moduli': np.array(effective_moduli),
        'max_strains': max_strains,
        'regime_boundaries': regime_boundaries
    }
    
    return (strain_data_dict, modulus_data_dict, modulus_norm_eff_dict,
            modulus_norm_solid_dict, samples_with_data, aggregate_stats)


def _create_scientific_plots(
    plots_folder: Path,
    strain_data_dict: Dict,
    modulus_data_dict: Dict,
    modulus_norm_eff_dict: Dict,
    modulus_norm_solid_dict: Dict,
    samples_with_data: List[str],
    sample_colors_dict: Dict,
    aggregate_stats: Dict,
    plot_style: Dict,
    sample_metadata_path: Path,
    verbose: bool = False
) -> None:
    """
    Create all scientific plots for cross-sample comparison.
    
    Parameters
    ----------
    plots_folder : Path
        Output folder for plots
    strain_data_dict : dict
        Strain arrays per sample type
    modulus_data_dict : dict
        Modulus arrays per sample type
    modulus_norm_eff_dict : dict
        Modulus normalized by effective modulus
    modulus_norm_solid_dict : dict
        Modulus normalized by solid material modulus
    samples_with_data : list
        Sample types with data
    sample_colors_dict : dict
        Colors for each sample type
    aggregate_stats : dict
        Statistical data for plots
    plot_style : dict
        Plot style configuration
    sample_metadata_path : Path
        Path to sample_metadata.json for saving properties
    verbose : bool
        Print progress
    """
    plot_format = plot_style['format']
    plot_dpi = plot_style['dpi']
    
    # Filter colors to only include samples with data, maintaining order
    sample_colors_with_data = [sample_colors_dict[st] for st in samples_with_data]
    sample_colors_filtered = {st: sample_colors_dict[st] for st in samples_with_data}
    
    # 1. Stiffness contrast ratio
    if verbose:
        print(f"\n  Creating stiffness contrast ratio plots...")
    
    contrast_ratios = aggregate_stats['densif_moduli'] / aggregate_stats['effective_moduli']
    contrast_std = np.zeros_like(contrast_ratios)
    
    contrast_figures = create_statistical_plots(
        sample_types=samples_with_data,
        values=contrast_ratios,
        std_values=contrast_std,
        colors=sample_colors_with_data,
        ylabel='Stiffness Contrast Ratio ($E_{densif} / E_{eff}$)',
        title_prefix='Stiffness Contrast Ratio',
        value_format='.2f',
        figsize=(10, 6),
        plot_style=plot_style
    )
    
    for fig_name, fig in contrast_figures.items():
        ax = fig.axes[0]
        ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.5,
                   label='Unity (no contrast)', zorder=0)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, fontsize=plot_style['legend_size'])
        fig.savefig(plots_folder / f'stiffness_contrast_{fig_name}.{plot_format}',
                   dpi=plot_dpi)
        plt.close(fig)
    
    if verbose:
        print(f"    ✓ Saved 6 stiffness contrast ratio plots")
    
    # 2. Jamming strain comparison
    if verbose:
        print(f"\n  Creating jamming strain comparison plots...")
    
    jamming_figures = create_statistical_plots(
        sample_types=samples_with_data,
        values=aggregate_stats['jamming_strains'],
        std_values=aggregate_stats['jamming_std'],
        colors=sample_colors_with_data,
        ylabel='Jamming Strain (mm/mm)',
        title_prefix='Jamming Strain',
        value_format='.4f',
        figsize=(10, 6),
        plot_style=plot_style,
        orientation='horizontal'
    )
    
    for fig_name, fig in jamming_figures.items():
        fig.savefig(plots_folder / f'jamming_strain_{fig_name}.{plot_format}',
                   dpi=plot_dpi)
        plt.close(fig)
    
    if verbose:
        print(f"    ✓ Saved 6 jamming strain comparison plots")
    
    # 3. Safe Operating Range
    if verbose:
        print(f"\n  Creating safe operating range plots...")
    
    jam_yield_diff = aggregate_stats['jamming_strains'] - aggregate_stats['yield_strains']
    jam_yield_diff_std = np.sqrt(aggregate_stats['jamming_std']**2 + aggregate_stats['yield_std']**2)
    
    jam_yield_figures = create_statistical_plots(
        sample_types=samples_with_data,
        values=jam_yield_diff,
        std_values=jam_yield_diff_std,
        colors=sample_colors_with_data,
        ylabel='Jamming - Yield Strain (mm/mm)',
        title_prefix=r'Safe Operating Range ($\Delta\epsilon_{safe}$)',
        value_format='.4f',
        figsize=(10, 6),
        plot_style=plot_style
    )
    
    for fig_name, fig in jam_yield_figures.items():
        fig.savefig(plots_folder / f'jamming_yield_diff_{fig_name}.{plot_format}',
                   dpi=plot_dpi)
        plt.close(fig)
    
    if verbose:
        print(f"    ✓ Saved 6 jamming-yield strain difference plots")
    
    # 4. Regime visualization (traffic light bars)
    if verbose:
        print(f"\n  Creating traffic light regime visualization...")
    
    if aggregate_stats['regime_boundaries']:
        fig_horiz = plot_traffic_light_regime_bars(
            regime_boundaries_dict=aggregate_stats['regime_boundaries'],
            sample_colors=sample_colors_filtered,
            max_values=aggregate_stats['max_strains'],
            orientation='horizontal',
            output_path=plots_folder / f'regime_progression_horizontal.{plot_format}',
            figsize=(12, 8),
            plot_name='Safe operating window bar chart',
            regime_names={'regime1': 'Elastic','regime2': 'Plateau','regime3': 'Densification'},
            plot_style=plot_style,
            xlabel='Normalized Strain'
        )
        plt.close(fig_horiz)
        """
        fig_vert = plot_traffic_light_regime_bars(
            regime_boundaries_dict=aggregate_stats['regime_boundaries'],
            sample_colors=sample_colors_filtered,
            max_values=aggregate_stats['max_strains'],
            orientation='vertical',
            output_path=plots_folder / f'regime_progression_vertical.{plot_format}',
            figsize=(10, 10)
        )
        plt.close(fig_vert)
        """
        if verbose:
            print(f"    ✓ Saved traffic light regime plot")
    
    # 5. Tangent modulus evolution plots
    if verbose:
        print(f"\n  Creating tangent modulus evolution plots...")
    
    if len(modulus_data_dict) > 0:
        # Raw modulus
        for log_scale, suffix in [(False, 'linear'), (True, 'log')]:
            fig = _plot_normalized_with_reference(
                x_data_dict=strain_data_dict,
                y_data_dict=modulus_data_dict,
                sample_colors=sample_colors_filtered,
                xlabel='Normalized Strain',
                ylabel='Tangent Modulus (MPa)',
                title='Tangent Modulus Evolution',
                figsize=(14, 6),
                x_log_scale=False,
                y_log_scale=log_scale,
                plot_style=plot_style
            )
            fig.savefig(plots_folder / f'modulus_evolution_{suffix}.{plot_format}',
                       dpi=plot_dpi)
            plt.close(fig)
        
        if verbose:
            print(f"    ✓ Saved 2 raw modulus evolution plots")
        
        # Normalized by effective modulus
        if len(modulus_norm_eff_dict) > 0:
            for log_scale, suffix in [(False, 'linear'), (True, 'log')]:
                fig = _plot_normalized_with_reference(
                    x_data_dict=strain_data_dict,
                    y_data_dict=modulus_norm_eff_dict,
                    sample_colors=sample_colors_filtered,
                    xlabel='Normalized Strain',
                    ylabel='Normalized Tangent Modulus ($E_{tan} / E_{eff}$)',
                    title='Normalized Tangent Modulus by Effective Modulus',
                    figsize=(14, 6),
                    x_log_scale=False,
                    y_log_scale=log_scale,
                    plot_style=plot_style
                )
                fig.savefig(plots_folder / f'modulus_norm_effective_{suffix}.{plot_format}',
                           dpi=plot_dpi)
                plt.close(fig)
            
            if verbose:
                print(f"    ✓ Saved 2 effective-normalized modulus plots")
        
        # Normalized by solid material modulus
        if len(modulus_norm_solid_dict) > 0:
            for log_scale, suffix in [(False, 'linear'), (True, 'log')]:
                fig = _plot_normalized_with_reference(
                    x_data_dict=strain_data_dict,
                    y_data_dict=modulus_norm_solid_dict,
                    sample_colors=sample_colors_filtered,
                    xlabel='Normalized Strain',
                    ylabel='Normalized Tangent Modulus ($E_{tan} / E_{solid}$)',
                    title='Normalized Tangent Modulus by Solid Material Modulus',
                    figsize=(14, 6),
                    x_log_scale=False,
                    y_log_scale=log_scale,
                    plot_style=plot_style
                )
                fig.savefig(plots_folder / f'modulus_norm_solid_{suffix}.{plot_format}',
                           dpi=plot_dpi)
                plt.close(fig)
            
            if verbose:
                print(f"    ✓ Saved 2 solid-normalized modulus plots")
    
    # Save Stiffness Contrast Ratio and Safe Operating Range to sample_metadata.json
    if verbose:
        print(f"\n  Saving properties to sample_metadata.json...")
    
    from metatextile_mechanalyzer.core.sample_metadata import AddSampleMetadataProperty
    
    # Prepare Stiffness Contrast Ratio data
    stiffness_contrast_dict = {}
    for i, sample_type in enumerate(samples_with_data):
        stiffness_contrast_dict[sample_type] = float(contrast_ratios[i])
    
    # Prepare Safe Operating Range data (jamming - yield)
    safe_operating_range_dict = {}
    for i, sample_type in enumerate(samples_with_data):
        safe_operating_range_dict[sample_type] = float(jam_yield_diff[i])
    
    # Save Stiffness Contrast Ratio
    try:
        AddSampleMetadataProperty(
            sample_metadata_path=sample_metadata_path,
            property_name='stiffness_contrast_ratio',
            property_values=stiffness_contrast_dict,
            property_description='Ratio of densification modulus to effective modulus (E_densif / E_eff)',
            overwrite=True
        )
        if verbose:
            print(f"    ✓ Saved stiffness_contrast_ratio to sample_metadata.json")
    except Exception as e:
        if verbose:
            print(f"    ⚠ Failed to save stiffness_contrast_ratio: {e}")
    
    # Save Safe Operating Range
    try:
        AddSampleMetadataProperty(
            sample_metadata_path=sample_metadata_path,
            property_name='safe_operating_range',
            property_values=safe_operating_range_dict,
            property_description='Safe operating strain range (jamming_strain - yield_strain)',
            overwrite=True
        )
        if verbose:
            print(f"    ✓ Saved safe_operating_range to sample_metadata.json")
    except Exception as e:
        if verbose:
            print(f"    ⚠ Failed to save safe_operating_range: {e}")


def _process_sample_type(
    sample_type, sample_db, roi_boundaries, config, material_props,
    scientific_plot_data, effective_modulus_strain_dict,
    n_samples, window_fraction, n_iterations, poly_degree,
    config_file, sample_metadata_path, breakage_data, all_results,
    metadata_updates, diagnostic_folder, plot_style, verbose
):
    """Process a single sample type (per_type mode)"""
    # Get sample metadata
    metadata = GetSampleMetadata(sample_type, sample_metadata_path)
    effective_modulus = metadata.get('effective_modulus', None)
    equivalent_area = metadata.get('equivalent_area', None)
    fabrication_type = metadata.get('fabrication_type', None)
    
    # Get material elastic modulus for this sample type
    material_elastic_modulus_solid = None
    if material_props is not None:
        sample_materials = config.get('sample_materials', {})
        material_name = sample_materials.get(sample_type, None)
        if material_name and material_name in material_props.get('materials', {}):
            material_elastic_modulus_solid = material_props['materials'][material_name].get('elastic_modulus_solid', None)
        elif verbose and material_name:
            print(f"  ⚠ Material '{material_name}' not found for {sample_type}")
    
    # Get ROI boundaries for this sample type
    if sample_type not in roi_boundaries:
        print(f"⚠️  Skipping {sample_type}: no ROI boundaries in roi_config.json")
        return
    
    em_start = roi_boundaries[sample_type].get('em_start', None)
    em_end = roi_boundaries[sample_type].get('em_end', None)
    
    if effective_modulus is None or equivalent_area is None:
        print(f"⚠️  Skipping {sample_type}: missing effective_modulus or equivalent_area")
        return
    
    if em_start is None or em_end is None:
        print(f"⚠️  Skipping {sample_type}: missing em_start or em_end in roi_config.json")
        return
    
    # Calculate and store effective_modulus_strain
    effective_modulus_strain = em_start + (em_end - em_start)/2
    effective_modulus_strain_dict[sample_type] = float(effective_modulus_strain)
    
    # Get breakage tests for this sample type
    if sample_type not in breakage_data:
        print(f"⚠️  No breakage data for {sample_type}")
        return
    
    sample_results = []
    ultimate_strengths = []  # Track ultimate strength for each test
    
    # Initialize scientific plot data collectors for this sample type
    scientific_plot_data['strain_arrays'][sample_type] = []
    scientific_plot_data['modulus_arrays'][sample_type] = []
    scientific_plot_data['effective_moduli'][sample_type] = effective_modulus
    scientific_plot_data['material_moduli'][sample_type] = material_elastic_modulus_solid
    scientific_plot_data['sample_colors'][sample_type] = GetSampleTypeRepresentativeColor(sample_metadata_path, sample_type)
    
    # Process each test
    for file_path, df in breakage_data[sample_type]:
        test_result = _process_single_test(
            file_path, df,
            sample_type=sample_type,
            metadata=metadata,
            em_start=em_start,
            em_end=em_end,
            diagnostic_folder=diagnostic_folder,
            n_samples=n_samples,
            window_fraction=window_fraction,
            n_iterations=n_iterations,
            poly_degree=poly_degree,
            plot_style=plot_style,
            verbose=verbose,
            debug=True
        )
        
        # Track ultimate strengths
        ultimate_strengths.append(test_result['ultimate_strength'])
        
        # Collect data for scientific plots
        scientific_plot_data['strain_arrays'][sample_type].append(
            test_result['modulus_data']['sampled_strain']
        )
        scientific_plot_data['modulus_arrays'][sample_type].append(
            test_result['modulus_data']['modulus_filtered']
        )
        
        sample_results.append(test_result)
    
    # Aggregate results for sample type (use median)
    if len(sample_results) > 0:
        all_results[sample_type] = sample_results
        
        # Compute aggregate ultimate strength
        ultimate_strength_median = float(np.median(ultimate_strengths))
        ultimate_strength_std = float(np.std(ultimate_strengths, ddof=1)) if len(ultimate_strengths) > 1 else 0.0
        
        # Compute aggregate features for metadata
        # Extract feature keys (excluding the diagnostic plot path)
        feature_keys = (k for k in sample_results[0]['features'].keys()) 
        aggregate_features = {}
        
        for key in feature_keys:
            values = [r['features'][key] for r in sample_results]
            aggregate_features[key] = float(np.median(values))
            aggregate_features[key + '_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        
        # Add fabrication_type (same for all tests)
        aggregate_features['fabrication_type'] = fabrication_type
        
        metadata_updates[sample_type] = {
            'ultimate_strength': ultimate_strength_median,
            'ultimate_strength_std': ultimate_strength_std,
            'modulus_features': aggregate_features
        }
        
        if verbose:
            print(f"  ✓ Processed {len(sample_results)} tests")
            print(f"  Starting EM ROI {em_start:.4f}:")
            print(f"    Ultimate strength: {ultimate_strength_median:.2f} ± {ultimate_strength_std:.2f} MPa")
            print(f"    Yield strain: {aggregate_features['yield_strain']:.4f} ± {aggregate_features['yield_strain_std']:.4f}")
            if fabrication_type.lower() == 'braided' and 'jamming_strain' in aggregate_features:
                print(f"    Jamming strain: {aggregate_features['jamming_strain']:.4f} ± {aggregate_features['jamming_strain_std']:.4f}")


def _process_single_sample(
    sample_id, sample_type, sample_db, em_start, em_end,
    scientific_plot_data, effective_modulus_strain_dict,
    n_samples, window_fraction, n_iterations, poly_degree,
    config_file, config, material_props, breakage_data, all_results,
    metadata_updates, diagnostic_folder, plot_style, sample_metadata_path, verbose
):
    """Process a single individual sample (per_sample mode)"""
    if verbose:
        print(f"  Processing sample: {sample_id}")
    
    # Get sample metadata using sample_type (not individual sample_id)
    sample = sample_db.get_sample(sample_type)
    if not sample:
        if verbose:
            print(f"    ⚠️  Sample type {sample_type} not found in database")
        return
    
    effective_modulus = sample.effective_modulus
    equivalent_area = sample.equivalent_area
    fabrication_type = sample.fabrication_type
    
    # Get material elastic modulus for this sample type
    material_elastic_modulus_solid = None
    if material_props is not None:
        sample_materials = config.get('sample_materials', {})
        material_name = sample_materials.get(sample_type, None)
        if material_name and material_name in material_props.get('materials', {}):
            material_elastic_modulus_solid = material_props['materials'][material_name].get('elastic_modulus_solid', None)
    
    # Calculate and store effective_modulus_strain
    effective_modulus_strain = em_start + (em_end - em_start)/2
    effective_modulus_strain_dict[sample_id] = float(effective_modulus_strain)
    
    # Initialize scientific plot data for this sample type if not exists
    if sample_type not in scientific_plot_data['strain_arrays']:
        scientific_plot_data['strain_arrays'][sample_type] = []
        scientific_plot_data['modulus_arrays'][sample_type] = []
        scientific_plot_data['effective_moduli'][sample_type] = effective_modulus
        scientific_plot_data['material_moduli'][sample_type] = material_elastic_modulus_solid
        scientific_plot_data['sample_colors'][sample_type] = GetSampleTypeRepresentativeColor(sample_metadata_path, sample_type)
    
    # Find the test file for this sample_id
    # The sample_id should correspond to a test file name (without extension and without -results suffix)
    test_file_found = False
    test_result = None
    
    # Look through all sample types to find the matching test file
    for st, test_files in breakage_data.items():
        for file_path, df in test_files:
            test_name = file_path.stem
            # Remove -results suffix if present
            if test_name.endswith('-results'):
                test_name = test_name[:-8]  # Remove '-results'
            if test_name == sample_id:
                # Found the matching test file
                test_result = _process_single_test(
                    file_path, df,
                    sample_type=sample_type,
                    metadata={
                        'effective_modulus': effective_modulus,
                        'equivalent_area': equivalent_area,
                        'fabrication_type': fabrication_type.value if hasattr(fabrication_type, 'value') else str(fabrication_type)
                    },
                    em_start=em_start,
                    em_end=em_end,
                    diagnostic_folder=diagnostic_folder,
                    n_samples=n_samples,
                    window_fraction=window_fraction,
                    n_iterations=n_iterations,
                    poly_degree=poly_degree,
                    plot_style=plot_style,
                    verbose=verbose,
                    debug=True
                )
                test_file_found = True
                break
        if test_file_found:
            break
    
    if not test_file_found:
        if verbose:
            print(f"    ⚠️  Test file for sample {sample_id} not found in breakage data")
        return
    
    # Store results under sample_type (not sample_id) to match scientific plot expectations
    if sample_type not in all_results:
        all_results[sample_type] = []
    all_results[sample_type].append(test_result)
    
    # Collect data for scientific plots (under sample_type)
    scientific_plot_data['strain_arrays'][sample_type].append(
        test_result['modulus_data']['sampled_strain']
    )
    scientific_plot_data['modulus_arrays'][sample_type].append(
        test_result['modulus_data']['modulus_filtered']
    )
    
    # Update metadata for this sample type (aggregate across processed samples)
    if sample_type not in metadata_updates:
        metadata_updates[sample_type] = {
            'ultimate_strength': test_result['ultimate_strength'],
            'ultimate_strength_std': 0.0,  # Will be computed later if multiple samples
            'modulus_features': test_result['features']
        }
    else:
        # If multiple samples for this type, we need to aggregate
        # For now, just keep the last one (this is a simplification)
        metadata_updates[sample_type]['ultimate_strength'] = test_result['ultimate_strength']
        metadata_updates[sample_type]['modulus_features'] = test_result['features']
    
    if verbose:
        print(f"    ✓ Sample {sample_id} processed (per-sample mode)")
        print(f"      Ultimate strength: {test_result['ultimate_strength']:.2f} MPa")
        print(f"      Yield strain: {test_result['features']['yield_strain']:.4f}")


def run_modulus_variation_analysis(
    config_path: Path,
    n_samples: int = 100,
    window_fraction: float = 0.01,
    n_iterations: int = 20,
    poly_degree: int = 2,
    verbose: bool = False
) -> Dict:
    """
    Run Part 1 of modulus variation analysis.
    
    Computes tangent modulus using raw and filtered strategies,
    extracts main features, and creates diagnostic plots.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    n_samples : int
        Number of tangent modulus points to compute
    window_fraction : float
        Window fraction for raw strategy
    n_iterations : int
        Number of iterations for raw strategy
    poly_degree : int
        Polynomial degree for filtered strategy
    verbose : bool
        Print progress
    
    Returns
    -------
    results : dict
        Analysis results for all samples
    """
    # Load all configurations
    config, material_props, roi_config, sample_metadata_path = _load_analysis_configuration(
        config_path, verbose
    )
    roi_boundaries = roi_config.get('roi_boundaries', {})
    roi_mode = roi_config.get('mode', 'per_type')  # Default to per_type for backward compatibility
    
    # Resolve config file path
    if config_path.is_dir():
        config_file = config_path / 'analysis_config.json'
    else:
        config_file = config_path
    
    # Get plot style and sample types
    plot_style = get_plot_style(config_file)
    sample_types = GetSampleTypes(config_file)
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"MODULUS VARIATION ANALYSIS - PART 1")
        print(f"{'='*70}")
        print(f"Sample types: {sample_types}")
        print(f"Parameters:")
        print(f"  - n_samples: {n_samples}")
        print(f"  - window_fraction: {window_fraction}")
        print(f"  - n_iterations: {n_iterations}")
        print(f"  - poly_degree: {poly_degree}")
    
    # Get data
    breakage_data = GetData(config_file, 'Breakage', organize_by_sample=True)
    
    # Get output folders (creates all subfolders: plots and diagnostic_plots)
    output_paths = get_analysis_output_folder(config_file, 'stiffness', 'modulus_variation')
    diagnostic_folder = output_paths['diagnostic_plots']
    
    # Process each sample type
    all_results = {}
    metadata_updates = {}
    effective_modulus_strain_dict = {}  # Track effective_modulus_strain for each sample type
    
    # Scientific plot data collection (gathered during main loop)
    scientific_plot_data = {
        'strain_arrays': {},        # {sample_type: [strain arrays from all tests]}
        'modulus_arrays': {},       # {sample_type: [modulus arrays from all tests]}
        'effective_moduli': {},     # {sample_type: effective_modulus}
        'material_moduli': {},      # {sample_type: elastic_modulus_solid from material}
        'sample_colors': {}         # {sample_type: color}
    }
    
    # Load sample database to get individual samples
    from metatextile_mechanalyzer.core.sample_metadata import load_sample_database
    sample_db = load_sample_database(sample_metadata_path)
    
    if roi_mode == 'per_sample':
        # Process each individual sample that has ROI boundaries
        for sample_id in roi_boundaries.keys():
            if verbose:
                print(f"  Processing sample: {sample_id}")
            
            # Extract sample type from sample_id (everything before first #, stripped of trailing -)
            sample_type = sample_id.split('#')[0].rstrip('-')
            
            # Get ROI boundaries for this specific sample
            em_start = roi_boundaries[sample_id].get('em_start', None)
            em_end = roi_boundaries[sample_id].get('em_end', None)
            
            if em_start is None or em_end is None:
                if verbose:
                    print(f"    ⚠️  Skipping {sample_id}: missing em_start or em_end in roi_config.json")
                continue
            
            # Process this individual sample
            _process_single_sample(
                sample_id, sample_type, sample_db, em_start, em_end,
                scientific_plot_data, effective_modulus_strain_dict,
                n_samples, window_fraction, n_iterations, poly_degree,
                config_file, config, material_props, breakage_data, all_results,
                metadata_updates, diagnostic_folder, plot_style, sample_metadata_path, verbose
            )
    else:
        # Original per_type processing
        for sample_type in sample_types:
            _process_sample_type(
                sample_type, sample_db, roi_boundaries, config, material_props,
                scientific_plot_data, effective_modulus_strain_dict,
                n_samples, window_fraction, n_iterations, poly_degree,
                config_file, sample_metadata_path, breakage_data, all_results,
                metadata_updates, diagnostic_folder, plot_style, verbose
            )

    # =========================================================================
    # SCIENTIFIC PLOTS - Cross-sample comparisons
    # =========================================================================
    if verbose:
        print(f"\n{'='*70}")
        print(f"CREATING SCIENTIFIC PLOTS")
        print(f"{'='*70}")
    
    plots_folder = output_paths['plots']
    
    # Prepare aggregated data
    (strain_data_dict, modulus_data_dict, modulus_norm_eff_dict,
     modulus_norm_solid_dict, samples_with_data, aggregate_stats) = _prepare_scientific_plot_data(
        all_results, metadata_updates, scientific_plot_data, sample_types
    )
    
    # Create all scientific plots
    _create_scientific_plots(
        plots_folder,
        strain_data_dict,
        modulus_data_dict,
        modulus_norm_eff_dict,
        modulus_norm_solid_dict,
        samples_with_data,
        scientific_plot_data['sample_colors'],
        aggregate_stats,
        plot_style,
        sample_metadata_path,
        verbose
    )
    
    if verbose:
        print(f"\n✓ Scientific plots complete")
        print(f"  Total plots created: {14 + (6 if len(modulus_data_dict) > 0 else 0)}")
        print(f"  Plots saved to: {plots_folder}")
    
    # Save results using centralized utility
    save_analysis_results(
        results_dict=all_results,
        output_folder=output_paths['analysis'],
        filename='results.json',
        backup=False,
        verbose=verbose
    )
    
    if verbose:
        print(f"\n✓ Part 1 analysis complete")
    
    # Update sample metadata
    # Reorganize metadata_updates to group by property name across all sample types
    if metadata_updates:
        # Get all unique property names
        all_prop_names = set()
        for sample_updates in metadata_updates.values():
            all_prop_names.update(sample_updates.keys())
        
        # Add each property across all sample types
        for prop_name in all_prop_names:
            prop_values = {}
            for sample_type, updates in metadata_updates.items():
                if prop_name in updates:
                    prop_values[sample_type] = updates[prop_name]
            
            # Determine property description
            if prop_name == 'ultimate_strength':
                prop_description = "Ultimate strength (maximum stress) from breakage tests (MPa)"
            elif prop_name == 'ultimate_strength_std':
                prop_description = "Standard deviation of ultimate strength across tests (MPa)"
            elif 'modulus_features' in prop_name:
                prop_description = f"Aggregated {prop_name} from tangent modulus analysis"
            else:
                prop_description = f"Property {prop_name} from modulus variation analysis"
            
            # Add property to metadata
            AddSampleMetadataProperty(
                sample_metadata_path,
                prop_name,
                prop_values,
                property_description=prop_description,
                overwrite=True
            )
        
        if verbose:
            print(f"  Metadata updated with {len(all_prop_names)} properties for {len(metadata_updates)} sample types")
    
    # Add effective_modulus_strain property
    if effective_modulus_strain_dict:
        # For per_sample mode, aggregate effective_modulus_strain per sample_type
        if roi_mode == 'per_sample':
            aggregated_effective_modulus_strain = {}
            # Group by sample_type and compute median
            sample_type_groups = {}
            for sample_id, em_strain in effective_modulus_strain_dict.items():
                sample_type = sample_id.split('#')[0].rstrip('-')
                if sample_type not in sample_type_groups:
                    sample_type_groups[sample_type] = []
                sample_type_groups[sample_type].append(em_strain)
            
            # Compute median for each sample_type
            for sample_type, em_strains in sample_type_groups.items():
                aggregated_effective_modulus_strain[sample_type] = float(np.median(em_strains))
            
            AddSampleMetadataProperty(
                sample_metadata_path,
                'effective_modulus_strain',
                aggregated_effective_modulus_strain,
                property_description="Aggregated effective modulus strain (median across samples): em_start + (em_end - em_start)/2",
                overwrite=True
            )
        else:
            # For per_type mode, use the existing dict directly
            AddSampleMetadataProperty(
                sample_metadata_path,
                'effective_modulus_strain',
                effective_modulus_strain_dict,
                property_description="Effective modulus strain range: em_start + (em_end - em_start)/2",
                overwrite=True
            )
        if verbose:
            print(f"  Added effective_modulus_strain for {len(aggregated_effective_modulus_strain) if roi_mode == 'per_sample' else len(effective_modulus_strain_dict)} sample types")
    
    return all_results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run modulus variation analysis - Part 1')
    parser.add_argument('--config', type=str, required=True, help='Path to config folder')
    parser.add_argument('--n-samples', type=int, default=100, help='Number of tangent modulus points')
    parser.add_argument('--window-fraction', type=float, default=0.001, help='Window fraction for raw strategy')
    parser.add_argument('--n-iterations', type=int, default=10, help='Number of iterations for raw strategy')
    parser.add_argument('--poly-degree', type=int, default=3, help='Polynomial degree for filtered strategy')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    config_path = Path(args.config)
    run_modulus_variation_analysis(
        config_path,
        n_samples=args.n_samples,
        window_fraction=args.window_fraction,
        n_iterations=args.n_iterations,
        poly_degree=args.poly_degree,
        verbose=args.verbose
    )
