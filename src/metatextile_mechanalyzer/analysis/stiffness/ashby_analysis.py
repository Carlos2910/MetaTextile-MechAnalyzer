"""
Ashby Analysis - Dynamic State Trajectory Visualization
====================================

This module creates dynamic Ashby-style material property charts for textile metamaterials.
Instead of traditional static charts (one point per material), this implements a
"Dynamic State Trajectory" visualization strategy that shows how material properties
evolve through deformation states.

The analysis generates:
1. Modulus-Density trajectories (linear scale)
2. Modulus-Density trajectories (log scale)  
3. Normalized modulus-density with theoretical scaling laws
4. Safe operating range vs. stiffness contrast
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from metatextile_mechanalyzer.core.json_utils import load_json, save_analysis_results
from metatextile_mechanalyzer.core.material_config import load_material_config
from metatextile_mechanalyzer.core.sample_metadata import GetSampleMetadata, GetSampleTypeRepresentativeColor
from metatextile_mechanalyzer.analysis.utils.config_utils import get_plot_style, GetSampleTypes
from metatextile_mechanalyzer.analysis.utils.output_utils import get_analysis_output_folder, save_figure
from metatextile_mechanalyzer.analysis.utils.plot_utils import create_comparative_XY_plot
from metatextile_mechanalyzer.analysis.utils.curve_analysis import compute_relative_density


def run_ashby_analysis(
    config_path: Path,
    verbose: bool = False
) -> dict:
    """
    Run Ashby analysis with dynamic state trajectory visualization.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Dictionary containing plot paths and analysis results
    """
    if verbose:
        print("\n" + "="*70)
        print("ASHBY ANALYSIS - DYNAMIC STATE TRAJECTORIES")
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
    material_props_path = Path(config.get('material_config_path', 'configs/material_properties.json'))
    
    # Get sample types
    sample_types = GetSampleTypes(config_file)
    if not sample_types:
        print("❌ Error: No sample types found in config")
        return {}
    
    if verbose:
        print(f"Sample types: {sample_types}")
        print(f"Total samples: {len(sample_types)}")
    
    # Load material properties
    material_db = None
    if material_props_path.exists():
        material_db = load_material_config(material_props_path)
        if verbose:
            print(f"  ✓ Material properties loaded from {material_props_path}")
    
    # Create output directories
    output_paths = get_analysis_output_folder(config_file, 'stiffness', 'ashby')
    output_folder = output_paths['analysis']
    plots_folder = output_paths['plots']
    
    # Get plot style
    plot_style = get_plot_style(config_file)
    
    # Get plot format and dpi (use regular plot settings, not diagnostic)
    plot_format = plot_style.get('format', 'png')
    plot_dpi = plot_style.get('dpi', 300)
    
    if verbose:
        print(f"\n{'='*70}")
        print("COLLECTING SAMPLE DATA")
        print(f"{'='*70}")
    
    # Collect trajectory data for all sample types
    trajectory_data = _collect_trajectory_data(
        sample_types, 
        sample_metadata_path, 
        material_db,
        config,
        verbose
    )
    
    if verbose:
        print(f"\n{'='*70}")
        print("CREATING DYNAMIC TRAJECTORY PLOTS")
        print(f"{'='*70}")
    
    # Get sample colors
    sample_colors_list = [GetSampleTypeRepresentativeColor(sample_metadata_path, st) for st in sample_types]
    sample_colors = dict(zip(sample_types, sample_colors_list))
    
    plot_paths = []
    
    # Plot I: Modulus vs Relative Density (Linear Scale)
    if verbose:
        print("\n  Creating Plot I: Modulus-Density Trajectories (Linear)...")
    fig = _plot_modulus_density_trajectory(
        trajectory_data,
        sample_colors,
        plot_style,
        log_scale=False,
        title='Dynamic State Trajectory: Modulus vs. Relative Density',
        x_axis_label='Relative Density (-)',
        y_axis_label='Tangent Modulus (MPa)'
    )
    if fig:
        save_figure(fig, plots_folder, f'trajectory_modulus_density_linear', 
                   dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'trajectory_modulus_density_linear.{plot_format}'))
        plt.close(fig)
        if verbose:
            print(f"    ✓ Saved to trajectory_modulus_density_linear.{plot_format}")
    
    # Plot II: Modulus vs Relative Density (Log Scale)
    if verbose:
        print("\n  Creating Plot II: Modulus-Density Trajectories (Log)...")
    fig = _plot_modulus_density_trajectory(
        trajectory_data,
        sample_colors,
        plot_style,
        log_scale=True,
        title='Dynamic State Trajectory: Modulus vs. Relative Density',
        x_axis_label='Relative Density (-)',
        y_axis_label='Tangent Modulus (MPa) (log Scale)'
    )
    if fig:
        save_figure(fig, plots_folder, f'trajectory_modulus_density_log',
                   dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'trajectory_modulus_density_log.{plot_format}'))
        plt.close(fig)
        if verbose:
            print(f"    ✓ Saved to trajectory_modulus_density_log.{plot_format}")
    
    # Plot III: Normalized Modulus-Density with Theoretical Scaling Laws
    if verbose:
        print("\n  Creating Plot III: Normalized Trajectory with Scaling Laws...")
    fig = _plot_normalized_trajectory(
        trajectory_data,
        sample_colors,
        plot_style,
        title='Mechanism Crossover: log(E/Es) vs. log(ρ/ρs)',
        use_log_scale=True,
        label_x_axis= 'Relative Density (-) log(ρ/ρs)',
        label_y_axis= 'Relative Modulus (-) log(E/Es)'
    )
    if fig:
        save_figure(fig, plots_folder, f'trajectory_normalized_scaling',
                   dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'trajectory_normalized_scaling.{plot_format}'))
        plt.close(fig)
        if verbose:
            print(f"    ✓ Saved to trajectory_normalized_scaling.{plot_format}")

    # Plot IV: Normalized Modulus-Density with Theoretical Scaling Laws
    if verbose:
        print("\n  Creating Plot IV: Normalized Trajectory with Scaling Laws Linear...")
    fig = _plot_normalized_trajectory(
        trajectory_data,
        sample_colors,
        plot_style,
        title='Mechanism Crossover: E/Es vs. ρ/ρs',
        use_log_scale=False,
        label_x_axis= 'Relative Density (-) ρ/ρs',
        label_y_axis= 'Relative Modulus (-) E/Es'
    )
    if fig:
        save_figure(fig, plots_folder, f'trajectory_normalized_scaling_linear',
                   dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'trajectory_normalized_scaling_linear.{plot_format}'))
        plt.close(fig)
        if verbose:
            print(f"    ✓ Saved to trajectory_normalized_scaling_linear.{plot_format}")
    
    # Plot V: Safe Operating Range vs Stiffness Contrast (Braided only)
    if verbose:
        print("\n  Creating Plot V: Safe Operating Range vs. Stiffness Contrast...")
    fig = _plot_safe_range_vs_contrast(
        trajectory_data,
        sample_colors,
        plot_style,
        title='Performance Map: Safe Operating Range vs. Stiffness Contrast'
    )
    if fig:
        save_figure(fig, plots_folder, f'safe_range_vs_contrast',
                   dpi=plot_dpi, format=plot_format)
        plot_paths.append(str(plots_folder / f'safe_range_vs_contrast.{plot_format}'))
        plt.close(fig)
        if verbose:
            print(f"    ✓ Saved to safe_range_vs_contrast.{plot_format}")
    
    if verbose:
        print(f"\n✓ Dynamic trajectory plots complete")
        print(f"  Total plots created: {len(plot_paths)}")
        print(f"  Plots saved to: {plots_folder}")
    
    # Save results
    results = {
        'plots': plot_paths,
        'trajectory_data': {k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv 
                                for kk, vv in v.items() if not isinstance(vv, dict)}
                           for k, v in trajectory_data.items()}
    }
    
    # Save results using centralized utility
    save_analysis_results(
        results_dict=results,
        output_folder=output_folder,
        filename='ashby_results.json',
        backup=False,
        verbose=verbose
    )
    
    if verbose:
        print(f"\n✓ Ashby analysis complete")
    
    return results


def _collect_trajectory_data(
    sample_types: List[str],
    sample_metadata_path: Path,
    material_db,
    config: Dict,
    verbose: bool
) -> Dict:
    """
    Collect all data needed for trajectory plots.
    
    Returns
    -------
    trajectory_data : dict
        Dictionary with keys for each sample_type containing:
        - effective_modulus, plateau_modulus, densification_modulus
        - yield_strain, jamming_strain
        - relative_densities at each state
        - material properties
        - fabrication_type
    """
    trajectory_data = {}
    
    for sample_type in sample_types:
        if verbose:
            print(f"\n  Processing: {sample_type}")
        
        # Get sample metadata
        metadata = GetSampleMetadata(sample_type, sample_metadata_path)
        feats = metadata.get('modulus_features', {})
        
        # Get basic properties
        volume = metadata.get('volume', None)
        equiv_area = metadata.get('equivalent_area', None)
        height = metadata.get('height', None)
        fabrication_type = metadata.get('fabrication_type', 'unknown')
        
        # Get moduli
        effective_modulus = metadata.get('effective_modulus', None)
        yield_modulus = feats.get('yield_modulus', None)
        plateau_modulus = feats.get('plateau_modulus', None)
        densification_modulus = feats.get('densification_modulus', None)
        
        # Get strains
        effective_strain = metadata.get('effective_modulus_strain', None)
        yield_strain = feats.get('yield_strain', None)
        jamming_strain = feats.get('jamming_strain', None)
        plateau_start_strain = feats.get('plateau_start_strain', None)
        plateau_strain = plateau_start_strain + (jamming_strain-plateau_start_strain)/2 if plateau_start_strain and jamming_strain else None
        densification_strain = feats.get('densification_strain', None)

        # Get performance metrics
        safe_operating_range = metadata.get('safe_operating_range', None)
        stiffness_contrast = metadata.get('stiffness_contrast_ratio', None)
        
        # Get material properties
        sample_materials = config.get('sample_materials', {})
        material_name = sample_materials.get(sample_type, None)
        
        solid_density = None
        solid_modulus = None
        if material_name and material_db:
            material = material_db.get_material(material_name)
            if material:
                solid_density = material.density_solid
                solid_modulus = material.elastic_modulus_solid
            elif verbose:
                print(f"    ⚠ Material '{material_name}' not found")
        #print(f"    Solid density: {solid_density}, Solid modulus: {solid_modulus}")
        # Calculate relative densities at different states
        relative_densities = {}
        
        if all([volume, equiv_area, height]) is not None:
            try:
                # For lattice samples: only effective and yield
                if fabrication_type == 'lattice':
                    # Effective state (initial)
                    if effective_strain is not None:
                        relative_densities['effective'] = compute_relative_density(
                            volume, equiv_area, height, effective_strain
                        )
                    
                    # Yield state
                    if yield_strain is not None:
                        relative_densities['yield'] = compute_relative_density(
                            volume, equiv_area, height, yield_strain
                        )
                else:
                    # For braided samples: effective -> plateau -> densification
                    # Effective state (initial)
                    if effective_strain is not None:
                        relative_densities['effective'] = compute_relative_density(
                            volume, equiv_area, height, effective_strain
                        )
                    
                    # Plateau state
                    if plateau_strain is not None:
                        relative_densities['plateau'] = compute_relative_density(
                            volume, equiv_area, height, plateau_strain
                        )
                    
                    # Densification state  
                    if densification_strain is not None:
                        relative_densities['densification'] = compute_relative_density(
                            volume, equiv_area, height, densification_strain
                        )
                    
            except Exception as e:
                if verbose:
                    print(f"    ⚠ Error computing relative densities: {e}")
        
        trajectory_data[sample_type] = {
            'effective_modulus': effective_modulus,
            'plateau_modulus': plateau_modulus if fabrication_type != 'lattice' else yield_modulus,
            'densification_modulus': densification_modulus if fabrication_type != 'lattice' else None,
            'yield_strain': yield_strain,
            'jamming_strain': jamming_strain,
            'relative_densities': relative_densities,
            'solid_density': solid_density,
            'solid_modulus': solid_modulus,
            'fabrication_type': fabrication_type,
            'safe_operating_range': safe_operating_range,
            'stiffness_contrast_ratio': stiffness_contrast
        }
        
        if verbose:
            print(f"    Fabrication: {fabrication_type}")
            if fabrication_type == 'lattice':
                print(f"    E_eff: {effective_modulus}, Yield Modulus: {yield_modulus}")
                print(f"    Effective Strain: {effective_strain}, Yield Strain: {yield_strain}")
            else:
                print(f"    E_eff: {effective_modulus}, Plateau: {plateau_modulus}, Densif: {densification_modulus}")
                print(f"    Effective Strain: {effective_strain}, Plateau Strain: {plateau_strain}, Densification Strain: {densification_strain}")
            print(f"    Relative densities: {relative_densities}")
    
    return trajectory_data



def _plot_modulus_density_trajectory(
    trajectory_data: Dict,
    sample_colors: Dict[str, str],
    plot_style: Dict,
    log_scale: bool = False,
    title: str = 'Modulus vs. Density Trajectory',
    x_axis_label: str = 'Relative Density (-)',
    y_axis_label: str = 'Tangent Modulus (MPa)'
) -> Optional[plt.Figure]:
    """
    Plot I & II: Modulus vs Relative Density trajectories.
    
    Shows effective -> plateau -> densification modulus as connected trajectory.
    For lattice samples, shows only effective -> yield modulus.
    """
    def extract_densities(data, fabrication_type, palette, default_color):
        """Extract relative density data points with colors and state info."""
        points = []
        rel_dens = data['relative_densities']
        
        if fabrication_type == 'lattice':
            if 'effective' in rel_dens:
                points.append((rel_dens['effective'], palette.tones[0] if palette else default_color, 'effective'))
            if 'yield' in rel_dens:
                points.append((rel_dens['yield'], palette.tones[3] if palette else default_color, 'plateau'))
        else:
            if 'effective' in rel_dens:
                points.append((rel_dens['effective'], palette.tones[0] if palette else default_color, 'effective'))
            if 'plateau' in rel_dens:
                points.append((rel_dens['plateau'], palette.tones[3] if palette else default_color, 'plateau'))
            if 'densification' in rel_dens:
                points.append((rel_dens['densification'], palette.tones[-1] if palette else default_color, 'densification'))
        
        return points
    
    def extract_moduli(data, fabrication_type, palette, default_color):
        """Extract modulus data points with colors and state info."""
        points = []
        
        if fabrication_type == 'lattice':
            if data['effective_modulus'] is not None:
                points.append((data['effective_modulus'], palette.tones[0] if palette else default_color, 'effective'))
            if data['plateau_modulus'] is not None:
                points.append((data['plateau_modulus'], palette.tones[3] if palette else default_color, 'plateau'))
        else:
            if data['effective_modulus'] is not None:
                points.append((data['effective_modulus'], palette.tones[0] if palette else default_color, 'effective'))
            if data['plateau_modulus'] is not None:
                points.append((data['plateau_modulus'], palette.tones[3] if palette else default_color, 'plateau'))
            if data['densification_modulus'] is not None:
                points.append((data['densification_modulus'], palette.tones[-1] if palette else default_color, 'densification'))
        
        return points
    
    # Define state-based markers
    state_markers = {
        'effective': 'o',      # circle
        'plateau': 's',        # square
        'densification': 'D'   # diamond (rhombus)
    }
    
    # Define marker labels for second legend
    marker_labels = {
        'effective': 'Effective Modulus',
        'plateau': 'Plateau or Yield Modulus',
        'densification': 'Densification Modulus'
    }
    
    return create_comparative_XY_plot(
        trajectory_data=trajectory_data,
        sample_colors=sample_colors,
        plot_style=plot_style,
        x_data_func=extract_densities,
        y_data_func=extract_moduli,
        title=title,
        x_label=x_axis_label,
        y_label=y_axis_label,
        log_x=False,
        log_y=log_scale,
        connect_points=True,
        state_markers=state_markers,
        marker_labels=marker_labels,
        marker_size=200
    )


def _plot_normalized_trajectory(
    trajectory_data: Dict,
    sample_colors: Dict[str, str],
    plot_style: Dict,
    title: str = 'Normalized Trajectory',
    use_log_scale: bool = True,
    label_x_axis: str = 'Relative Density',
    label_y_axis: str = 'Relative Modulus'
) -> Optional[plt.Figure]:
    """
    Plot normalized modulus vs relative density trajectory.
    
    Args:
        trajectory_data: Dictionary with sample trajectory data
        sample_colors: Color mapping for samples
        plot_style: Plot style configuration
        title: Plot title
        use_log_scale: If True, use log scale for both axes (Plot III).
                      If False, use linear scale (additional plot).
    
    When use_log_scale=True (Plot III):
        Shows log(E/Es) vs log(ρ/ρs) with theoretical scaling laws.
        Demonstrates mechanism crossover from stretching (n=1) to bending (n=2) dominated.
    
    When use_log_scale=False:
        Shows E/Es vs ρ/ρs in linear scale.
    """
    def extract_normalized_densities(data, fabrication_type, palette, default_color):
        """Extract normalized density data points with colors and state info."""
        if not data['solid_density']:
            return []
        
        points = []
        rel_dens = data['relative_densities']
        
        if fabrication_type == 'lattice':
            if 'effective' in rel_dens:
                val = rel_dens['effective'] / data['solid_density'] if use_log_scale else rel_dens['effective'] / data['solid_density']
                points.append((val, palette.tones[0] if palette else default_color, 'effective'))
            if 'yield' in rel_dens:
                val = rel_dens['yield'] / data['solid_density'] if use_log_scale else rel_dens['yield'] / data['solid_density']
                points.append((val, palette.tones[3] if palette else default_color, 'plateau'))
        else:
            if 'effective' in rel_dens:
                val = rel_dens['effective'] / data['solid_density'] if use_log_scale else rel_dens['effective'] / data['solid_density']
                points.append((val, palette.tones[0] if palette else default_color, 'effective'))
            if 'plateau' in rel_dens:
                val = rel_dens['plateau'] / data['solid_density'] if use_log_scale else rel_dens['plateau'] / data['solid_density']
                points.append((val, palette.tones[3] if palette else default_color, 'plateau'))
            if 'densification' in rel_dens:
                val = rel_dens['densification'] / data['solid_density'] if use_log_scale else rel_dens['densification'] / data['solid_density']
                points.append((val, palette.tones[-1] if palette else default_color, 'densification'))
        
        return points
    
    def extract_normalized_moduli(data, fabrication_type, palette, default_color):
        """Extract normalized modulus data points with colors and state info."""
        if not data['solid_modulus']:
            return []
        
        points = []
        
        if fabrication_type == 'lattice':
            if data['effective_modulus'] is not None:
                val = data['effective_modulus'] / data['solid_modulus'] if use_log_scale else data['effective_modulus'] / data['solid_modulus']
                points.append((val, palette.tones[0] if palette else default_color, 'effective'))
            if data['plateau_modulus'] is not None:
                val = data['plateau_modulus'] / data['solid_modulus'] if use_log_scale else data['plateau_modulus'] / data['solid_modulus']
                points.append((val, palette.tones[3] if palette else default_color, 'plateau'))
        else:
            if data['effective_modulus'] is not None:
                val = data['effective_modulus'] / data['solid_modulus'] if use_log_scale else data['effective_modulus'] / data['solid_modulus']
                points.append((val, palette.tones[0] if palette else default_color, 'effective'))
            if data['plateau_modulus'] is not None:
                val = data['plateau_modulus'] / data['solid_modulus'] if use_log_scale else data['plateau_modulus'] / data['solid_modulus']
                points.append((val, palette.tones[3] if palette else default_color, 'plateau'))
            if data['densification_modulus'] is not None:
                val = data['densification_modulus'] / data['solid_modulus'] if use_log_scale else data['densification_modulus'] / data['solid_modulus']
                points.append((val, palette.tones[-1] if palette else default_color, 'densification'))
        
        return points
    
    def filter_has_material_props(sample_type, data):
        """Filter to include only samples with material properties."""
        return data['solid_density'] is not None and data['solid_modulus'] is not None
    
    # Define state-based markers
    state_markers = {
        'effective': 'o',      # circle
        'plateau': 's',        # square
        'densification': 'D'   # diamond (rhombus)
    }
    
    # Define marker labels for second legend
    marker_labels = {
        'effective': 'Effective Modulus',
        'plateau': 'Plateau or Yield Modulus',
        'densification': 'Densification Modulus'
    }
    
    # ---------------------------------------------------------
    # GENERATE THEORETICAL REFERENCE LINES
    # ---------------------------------------------------------
    margin_lines = None
    lines_colors = None
    
    # 1. Determine the X-range for the lines based on the plot type
    if use_log_scale:
        # Log Scale: Need logarithmic spacing to look straight/smooth across decades
        # Range: 0.01 to 1.0 (10^-2 to 10^0)
        x_theory = np.logspace(-2, 0, 100)
    else:
        # Linear Scale: Need linear spacing to define the parabola smoothly
        # Range: 0.0 to 1.0
        x_theory = np.linspace(0, 1, 100)
        
    # 2. Calculate the Power Laws (Physics is the same for both)
    # n=1 (Stretching): E/Es = (rho/rhos)^1
    y_n1 = x_theory ** 1
    
    # n=2 (Bending): E/Es = (rho/rhos)^2
    y_n2 = x_theory ** 2
    
    # Create the plot
    fig = create_comparative_XY_plot(
        trajectory_data=trajectory_data,
        sample_colors=sample_colors,
        plot_style=plot_style,
        x_data_func=extract_normalized_densities,
        y_data_func=extract_normalized_moduli,
        title=title,
        x_label=label_x_axis,
        y_label=label_y_axis,
        log_x=use_log_scale,  # Already normalized in log if needed
        log_y=use_log_scale,  # Already normalized in log if needed
        connect_points=True,
        state_markers=state_markers,
        marker_labels=marker_labels,
        marker_size=200,
        filter_func=filter_has_material_props
    )
    
    # Add theoretical scaling law reference lines
    if fig is not None:
        ax = fig.axes[0]
        ax.plot(x_theory.tolist(), y_n1.tolist(), color='black', linewidth=2, 
                linestyle='--', label='n=1 (Stretching)', zorder=1)
        ax.plot(x_theory.tolist(), y_n2.tolist(), color='gray', linewidth=2, 
                linestyle='--', label='n=2 (Bending)', zorder=1)
        
        # Get existing legends (primary for sample colors, secondary for markers)
        # We need to add the reference lines to the primary legend without destroying the dual-legend setup
        # Get all current artists (includes both legends)
        legends = [child for child in ax.get_children() if isinstance(child, plt.matplotlib.legend.Legend)]
        
        if len(legends) >= 2:
            # We have dual legends - need to update the primary legend (first one added as artist)
            # Remove both legends temporarily
            for leg in legends:
                leg.remove()
            
            # Get the handles and labels from when they were last set
            # Re-create the primary legend with rectangles + reference lines
            handles, labels = ax.get_legend_handles_labels()
            
            # Find the sample type handles (should be the first N based on sample count)
            # The last 2 are the reference lines we just added
            n_samples = len(labels) - 2  # Subtract the 2 reference lines
            
            import matplotlib.patches as mpatches
            rect_handles = []
            for i in range(n_samples):
                handle = handles[i]
                if hasattr(handle, 'get_facecolor'):
                    color = handle.get_facecolor()
                elif hasattr(handle, 'get_color'):
                    color = handle.get_color()
                else:
                    color = 'gray'
                rect = mpatches.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black', linewidth=1)
                rect_handles.append(rect)
            
            # Add reference line handles
            rect_handles.extend(handles[-2:])
            
            # Create primary legend with rectangles for samples + reference lines
            primary_legend = ax.legend(rect_handles, labels,
                                      fontsize=plot_style['legend_size'], loc='upper left',
                                      handlelength=2, handleheight=1.5,
                                      labelspacing=0.8, borderpad=1.0, framealpha=0.9)
            
            # Re-create the marker legend
            marker_handles = []
            for marker_key, marker_label in marker_labels.items():
                marker_shape = state_markers.get(marker_key, 's')
                handle = plt.Line2D([0], [0], marker=marker_shape, color='w',
                                  markerfacecolor='gray', markersize=10,
                                  markeredgecolor='black', linewidth=1.5,
                                  label=marker_label, linestyle='None')
                marker_handles.append(handle)
            
            # Add both legends
            ax.add_artist(primary_legend)
            ax.legend(handles=marker_handles, fontsize=plot_style['legend_size'],
                     loc='lower right', title='Marker Labels',
                     handlelength=2, handleheight=1.5,
                     labelspacing=0.8, borderpad=1.0, framealpha=0.9)
        else:
            # Single legend case - just update it to include reference lines
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, fontsize=plot_style['legend_size'], loc='best',
                     handlelength=2, handleheight=1.5, labelspacing=0.8, borderpad=1.0,
                     framealpha=0.9)
    
    return fig


def _plot_safe_range_vs_contrast(
    trajectory_data: Dict,
    sample_colors: Dict[str, str],
    plot_style: Dict,
    title: str = 'Safe Operating Range vs. Stiffness Contrast'
) -> Optional[plt.Figure]:
    """
    Plot IV: Safe Operating Range vs Stiffness Contrast Ratio.
    
    Only includes braided samples. All points use circle markers.
    """
    def extract_safe_range(data, fabrication_type, palette, default_color):
        """Extract safe operating range data."""
        safe_range = data.get('safe_operating_range')
        if safe_range is not None:
            return [(safe_range, default_color)]
        return []
    
    def extract_contrast(data, fabrication_type, palette, default_color):
        """Extract stiffness contrast ratio."""
        contrast = data.get('stiffness_contrast_ratio')
        if contrast is not None and contrast > 0:
            return [(contrast, default_color)]
        return []
    
    def filter_braided_only(sample_type, data):
        """Filter to include only braided samples."""
        return data['fabrication_type'] == 'braided'
    
    # Create marker dict with circles for all samples
    circle_markers = {sample_type: 'o' for sample_type in trajectory_data.keys()}
    
    return create_comparative_XY_plot(
        trajectory_data=trajectory_data,
        sample_colors=sample_colors,
        plot_style=plot_style,
        x_data_func=extract_safe_range,
        y_data_func=extract_contrast,
        title=title,
        x_label='Safe Operating Range (jamming strain - yield strain)',
        y_label='Stiffness Contrast Ratio',
        log_x=False,
        log_y=False,
        connect_points=False,  # Single points, no trajectories
        markers=circle_markers,
        marker_size=300,
        filter_func=filter_braided_only,
        figsize=(10, 8)
    )
