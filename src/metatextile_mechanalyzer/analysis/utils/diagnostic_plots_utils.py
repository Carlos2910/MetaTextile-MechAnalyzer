"""
Diagnostic Plots Utilities
===========================

This module contains all diagnostic plot functions used across the analysis pipeline.

Functions for creating diagnostic visualizations:
- Yield point detection plots
- Tangent modulus slope visualization
- Tangent modulus evolution plots
- Strategy comparison plots
- Regime feature plots
- Slope distribution diagnostic plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, Optional, Tuple


def create_yield_point_diagnostic_plot(
    strain: np.ndarray,
    stress: np.ndarray,
    strain_yield: float,
    stress_yield: float,
    effective_modulus: float,
    em_start: float,
    sample_type: str,
    test_name: str,
    output_path: Optional[str] = None,
    plot_format: str = 'png',
    plot_dpi: int = 300
):
    """
    Create diagnostic plot for yield point detection.
    
    All calculations for the yield point visualization are performed internally,
    including creating the initial modulus line and offset line.
    
    Shows the yield point with initial modulus line, offset line, and 
    zoomed view around the yield region.
    
    Parameters
    ----------
    strain : np.ndarray
        Full strain array (sampled data)
    stress : np.ndarray
        Full stress array (sampled data)
    strain_yield : float
        Detected yield strain
    stress_yield : float
        Detected yield stress
    effective_modulus : float
        Effective modulus value for the test
    em_start : float
        Starting strain for effective modulus region
    sample_type : str
        Sample type name
    test_name : str
        Test name
    output_path : str, optional
        Path to save the plot. If None, plot is displayed.
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
        
    Notes
    -----
    The plot shows:
    - Stress-strain curve (truncated at max stress)
    - Initial modulus line (from em_start with effective modulus slope)
    - Offset line (from em_start + 0.2% with effective modulus slope)
    - Yield point marker
    - Zoomed X axis: from 0 to yield strain + 10% tolerance
    - Zoomed Y axis: from 0 to yield stress + 15%
    """
    # Truncate data at maximum stress
    max_stress_idx = np.argmax(stress)
    strain_plot = strain[:max_stress_idx + 1]
    stress_plot = stress[:max_stress_idx + 1]
    
    # Find stress at em_start
    idx_em_start = np.argmin(np.abs(strain - em_start))
    em_start_stress = stress[idx_em_start]
    
    # Create lines for plotting
    offset = 0.002  # 0.2% offset
    offset_start_strain = em_start + offset
    
    # Create strain array for lines (from em_start to yield + 10%)
    strain_for_line = np.linspace(em_start, strain_yield * 1.1, 1000)
    
    # Initial modulus line: starts at em_start point with effective modulus slope
    initial_line_stress = em_start_stress + effective_modulus * (strain_for_line - em_start)
    
    # Offset line: starts at em_start + 0.2% with same slope
    offset_line_stress = em_start_stress + effective_modulus * (strain_for_line - offset_start_strain)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot stress-strain curve
    ax.plot(strain_plot, stress_plot, 'k-', linewidth=2, label='Stress-Strain Curve', zorder=1)
    
    # Plot initial modulus line
    ax.plot(strain_for_line, initial_line_stress, 'b--', linewidth=2, 
            label=f'Initial Modulus Line (E={effective_modulus:.1f} MPa)', zorder=2)
    
    # Plot offset line
    ax.plot(strain_for_line, offset_line_stress, 'g--', linewidth=2,
            label='Offset Line (0.2%)', zorder=2)
    
    # Mark em_start point
    ax.plot(em_start, em_start_stress, 'bs', markersize=10, 
            label=f'EM Start (ε={em_start:.4f})', zorder=4)
    
    # Mark offset start point
    ax.plot(offset_start_strain, em_start_stress, 'gs', markersize=10,
            label=f'Offset Start (ε={offset_start_strain:.4f})', zorder=4)
    
    # Mark yield point
    ax.plot(strain_yield, stress_yield, 'ro', markersize=12, 
            label=f'Yield Point (ε={strain_yield:.4f}, σ={stress_yield:.2f} MPa)', 
            zorder=5, markeredgewidth=2, markeredgecolor='darkred')
    
    # Add vertical line at yield strain
    ax.axvline(strain_yield, color='r', linestyle=':', linewidth=1.5, alpha=0.5, zorder=0)
    
    # Set axis limits: X from start to yield + 10% tolerance
    strain_tolerance = 0.1 * strain_yield
    x_min = 0
    x_max = strain_yield + strain_tolerance
    
    # Y-axis: from 0 to slightly above yield stress
    y_max = stress_yield * 1.15
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, y_max)
    
    # Labels and title
    ax.set_xlabel('Strain (mm/mm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Stress (MPa)', fontsize=12, fontweight='bold')
    ax.set_title(f'Yield Point Detection: {sample_type} - {test_name}\n' + 
                 f'0.2% Offset Method with Effective Modulus',
                 fontsize=14, fontweight='bold')
    
    # Legend
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add info text box
    info_text = (f'Effective Modulus: {effective_modulus:.2f} MPa\n'
                 f'Starting EM ROI: {em_start:.4f}\n'
                 f'Offset: 0.2%\n'
                 f'Yield Strain: {strain_yield:.4f}\n'
                 f'Yield Stress: {stress_yield:.2f} MPa')
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    # Save or show
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Use plot_format if provided in output_path, otherwise use parameter
        if not str(output_path).endswith(('.png', '.pdf', '.svg', '.jpg')):
            output_path = output_path.parent / f"{output_path.stem}.{plot_format}"
        fig.savefig(output_path, dpi=plot_dpi, bbox_inches='tight')
        plt.close(fig)


def create_diagnostic_plot_tangent_slopes(
    strain: np.ndarray,
    stress: np.ndarray,
    strain_refs: np.ndarray,
    modulus: np.ndarray,
    modulus_std: Optional[np.ndarray],
    sample_type: str,
    test_name: str,
    strategy: str,
    output_folder: Path,
    window_fraction: float = 0.001,
    plot_format: str = 'png',
    plot_dpi: int = 300
):
    """
    Create two separate diagnostic plots:
    1. Stress-Strain curve with visual tangent slope lines.
    2. Tangent modulus evolution vs Strain.
    
    Returns
    -------
    (slopes_plot_path, evolution_plot_path) : Tuple[Path, Path]
    """
    
    # ---------------------------------------------------------
    # PLOT 1: Stress-Strain Curve with Tangent Slopes
    # ---------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    
    # Plot full stress-strain curve
    ax1.plot(strain, stress, 'k-', linewidth=1.5, alpha=0.6, label='Stress-Strain Curve')
    
    # Calculate visual length for slope lines
    strain_range = strain.max() - strain.min()
    line_dx = strain_range * window_fraction
    
    slope_color = 'blue' if strategy == 'raw' else 'red'
    
    # Plot tangent modulus slopes (subsampled for clarity)
    step = max(1, len(strain_refs) // 100)
    
    for i in range(0, len(strain_refs), step):
        s_ref = strain_refs[i]
        E_tan = modulus[i]
        
        # Find corresponding stress
        stress_ref = np.interp(s_ref, strain, stress)
        
        # Define line segment
        x_pts = [s_ref - line_dx/4, s_ref + line_dx/4]
        y_pts = [stress_ref - E_tan * (line_dx/4), stress_ref + E_tan * (line_dx/4)]
        
        ax1.plot(x_pts, y_pts, color=slope_color, linewidth=1.5)

    # Reference points
    stress_refs = np.interp(strain_refs, strain, stress)
    ax1.scatter(strain_refs[::step], stress_refs[::step], 
                c='orange', s=20, zorder=5, alpha=0.8, label='Evaluated Points')
    
    # Add dummy line for legend
    ax1.plot([], [], color=slope_color, linewidth=1.5, label='Tangent Slope')
    ax1.set_xlabel('Strain (mm/mm)', fontsize=12)
    ax1.set_ylabel('Stress (MPa)', fontsize=12)
    ax1.set_title(f'{sample_type} - {test_name}\nLocal Tangent Slopes ({strategy})', fontsize=14)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Save Plot 1
    filename1 = f'{sample_type}_{test_name}_{strategy}_viz_slopes.{plot_format}'
    path1 = output_folder / filename1
    fig1.savefig(path1, dpi=plot_dpi, bbox_inches='tight')
    plt.close(fig1)

    # ---------------------------------------------------------
    # PLOT 2: Tangent Modulus Evolution
    # ---------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    
    # Modulus Curve
    ax2.plot(strain_refs, modulus, '-', color=slope_color, linewidth=2, label='Tangent Modulus')
    
    # Std Deviation Area
    if modulus_std is not None:
        ax2.fill_between(strain_refs, 
                         modulus - modulus_std, 
                         modulus + modulus_std, 
                         color=slope_color, alpha=0.2, 
                         label='Modulus Std Dev')
    
    ax2.set_xlabel('Strain (mm/mm)', fontsize=12)
    ax2.set_ylabel('Tangent Modulus (MPa)', fontsize=12)
    ax2.set_title(f'{sample_type} - {test_name}\nTangent Modulus Evolution ({strategy})', fontsize=14)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # Statistics Box
    stats_text = (f'Mean Modulus: {np.nanmean(modulus):.1f} MPa\n'
                  f'Max Modulus: {np.nanmax(modulus):.1f} MPa')
    ax2.text(0.02, 0.95, stats_text, transform=ax2.transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round'))

    # Save Plot 2
    filename2 = f'{sample_type}_{test_name}_{strategy}_modulus_evolution.{plot_format}'
    path2 = output_folder / filename2
    fig2.savefig(path2, dpi=plot_dpi, bbox_inches='tight')
    plt.close(fig2)


def create_diagnostic_plot_comparison(
    strain_raw: np.ndarray,
    modulus_raw: np.ndarray,
    strain_filt: np.ndarray,
    modulus_filt: np.ndarray,
    sample_type: str,
    test_name: str,
    output_folder: Path,
    plot_format: str = 'png',
    plot_dpi: int = 300
) -> Path:
    """
    Create diagnostic plot comparing raw and filtered tangent modulus curves.
    
    Parameters
    ----------
    strain_raw : np.ndarray
        Strain points from raw strategy
    modulus_raw : np.ndarray
        Tangent modulus from raw strategy
    strain_filt : np.ndarray
        Strain points from filtered strategy
    modulus_filt : np.ndarray
        Tangent modulus from filtered strategy
    sample_type : str
        Sample type identifier
    test_name : str
        Test name
    output_folder : Path
        Output folder
    
    Returns
    -------
    plot_path : Path
        Path to saved plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Primary plots: tangent modulus (linear scale)
    line_raw, = ax.plot(strain_raw, modulus_raw, 'b-', linewidth=1.5, alpha=0.7, label='Raw Strategy')
    line_filt, = ax.plot(strain_filt, modulus_filt, 'r-', linewidth=1.5, alpha=0.7, label='Filtered Strategy')

    ax.set_xlabel('Strain (mm/mm)')
    ax.set_ylabel('Tangent Modulus (MPa)')
    ax.set_title(f'{sample_type} - {test_name}\nTangent Modulus Comparison', fontsize=14)
    ax.grid(True, alpha=0.3)

    # Secondary axis: log10(Tangent Modulus)
    ax2 = ax.twinx()

    # Protect against non-positive modulus values when taking log10
    safe_mod_raw = np.where(np.isfinite(modulus_raw) & (modulus_raw > 0), modulus_raw, np.nan)
    safe_mod_filt = np.where(np.isfinite(modulus_filt) & (modulus_filt > 0), modulus_filt, np.nan)

    # Compute log10 values where valid
    with np.errstate(divide='ignore', invalid='ignore'):
        log_raw = np.log10(safe_mod_raw)
        log_filt = np.log10(safe_mod_filt)

    # Plot log traces with dashed lines matching colors
    line_log_raw, = ax2.plot(strain_raw, log_raw, color=line_raw.get_color(), linestyle='--', linewidth=1.2, alpha=0.7, label='log10(Raw)')
    line_log_filt, = ax2.plot(strain_filt, log_filt, color=line_filt.get_color(), linestyle='--', linewidth=1.2, alpha=0.7, label='log10(Filtered)')
    ax2.set_ylabel('log10(Tangent Modulus)')

    # Combine legends from both axes
    handles = [line_raw, line_filt, line_log_raw, line_log_filt]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc='best')

    filename = f'{sample_type}_{test_name}_comparison.{plot_format}'
    plot_path = output_folder / filename
    fig.savefig(plot_path, dpi=plot_dpi, bbox_inches='tight')
    plt.close(fig)


def create_diagnostic_plot_regime_features(
    strain: np.ndarray,
    stress: np.ndarray,
    features: Dict[str, float],
    effective_modulus: float,
    sample_type: str,
    test_name: str,
    strategy: str,
    output_folder: Path,
    plot_format: str = 'png',
    plot_dpi: int = 300
) -> Path:
    """
    Create diagnostic plot showing main features on stress-strain curve.
    
    Parameters
    ----------
    strain : np.ndarray
        Strain data
    stress : np.ndarray
        Stress data
    features : Dict[str, float]
        Dictionary containing detected features:
        For braided samples:
        - yield_strain
        - yield_stress
        - plateau_start_strain
        - plateau_middle_strain
        - plateau_end_strain
        - plateau_modulus
        - jamming_strain
        - densification_strain
        - densification_modulus
        For non-braided samples:
        - yield_strain
        - yield_stress
        - ultimate_strength_strain
    effective_modulus : float
        Effective modulus value
    sample_type : str
        Sample type identifier
    test_name : str
        Test name
    strategy : str
        Fabrication type ('braided', 'lattice', etc.)
    output_folder : Path
        Output folder for saving plot
    
    Returns
    -------
    plot_path : Path
        Path to saved plot
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot stress-strain curve
    ax.plot(strain, stress, 'k-', linewidth=2.5, label='Stress-Strain Curve')
    
    # Check if this is a braided sample
    is_braided = strategy.lower() == 'braided'
    
    if is_braided:
        # Braided sample - full regime analysis
        yield_strain = features['yield_strain']
        yield_stress = features['yield_stress']
        plateau_start = features['plateau_start_strain']
        plateau_middle_strain = features['plateau_middle_strain']
        plateau_end_strain = features['plateau_end_strain']
        plateau_modulus = features['plateau_modulus']
        jamming_strain = features['jamming_strain']
        densification_strain = features['densification_strain']
        densification_modulus = features['densification_modulus']
        
        # Background Colors
        ax.axvspan(0, plateau_start, alpha=0.15, color='green', label='Elastic/Transition')
        ax.axvspan(plateau_start, jamming_strain, alpha=0.15, color='#FFD700', label='Plateau (Mechanism)')
        ax.axvspan(jamming_strain, strain[-1], alpha=0.15, color='#FF9999', label='Densification')
        
        # Vertical Lines
        ax.axvline(yield_strain, color='blue', ls='--', lw=2, label=f'Yield ({yield_strain:.3f})')
        ax.axvline(jamming_strain, color='red', ls='-', lw=3, label=f'Jamming ({jamming_strain:.3f})')
        ax.axvline(densification_strain, color='darkred', ls=':', lw=2, label=f'Densif. Point ({densification_strain:.3f})')
        
        if abs(plateau_start - yield_strain) > 0.001:
            ax.axvline(plateau_start, color='orange', ls=':', lw=1.5, label=f'Plateau Start ({plateau_start:.3f})')
        
        ax.axvline(plateau_middle_strain, color='purple', ls=':', lw=1.5, label=f'Plateau Middle ({plateau_middle_strain:.3f})')
        ax.axvline(plateau_end_strain, color='brown', ls=':', lw=1.5, label=f'Plateau End ({plateau_end_strain:.3f})')
        
        # Plateau modulus line
        plateau_stress_at_middle = np.interp(plateau_middle_strain, strain, stress)
        plateau_x_line = np.linspace(plateau_middle_strain, strain[-1], 100)
        plateau_y_line = plateau_stress_at_middle + plateau_modulus * (plateau_x_line - plateau_middle_strain)
        ax.plot(plateau_x_line, plateau_y_line, 'purple', linewidth=2, label=f'Plateau Modulus ({plateau_modulus:.1f} MPa)')
        
        # Densification modulus line
        densif_stress_at_point = np.interp(densification_strain, strain, stress)
        if densification_modulus > 0:
            x_intercept = densification_strain - densif_stress_at_point / densification_modulus
            densif_x_line = np.linspace(max(0, x_intercept), densification_strain, 100)
            densif_y_line = densif_stress_at_point + densification_modulus * (densif_x_line - densification_strain)
            ax.plot(densif_x_line, densif_y_line, 'darkred', linewidth=2, label=f'Densif. Modulus ({densification_modulus:.1f} MPa)')
        
    else:
        # Non-braided sample - simplified plot
        yield_strain = features['yield_strain']
        ultimate_strength_strain = features['ultimate_strength_strain']
        
        # Background Colors
        ax.axvspan(0, yield_strain, alpha=0.15, color='green', label='Elastic')
        ax.axvspan(yield_strain, ultimate_strength_strain, alpha=0.15, color='#FFD700', label='Plastic/Work-hardening')
        ax.axvspan(ultimate_strength_strain, strain[-1], alpha=0.15, color='#FF9999', label='Failure')
        
        # Vertical Lines
        ax.axvline(yield_strain, color='blue', ls='--', lw=2, label=f'Yield ({yield_strain:.3f})')
        ax.axvline(ultimate_strength_strain, color='red', ls='-', lw=3, label=f'Ultimate Strength ({ultimate_strength_strain:.3f})')
    
    # Formatting
    ax.set_xlabel('Strain (mm/mm)', fontsize=12)
    ax.set_ylabel('Stress (MPa)', fontsize=12)
    ax.set_title(f'{sample_type} - {test_name}\
Mechanical Regimes ({strategy.capitalize()})', fontsize=14)
    
    ax.text(0.02, 0.95, f'E_eff = {effective_modulus:.1f} MPa', 
            transform=ax.transAxes, fontsize=12, 
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    filename = f'{sample_type}_{test_name}_{strategy}_features.{plot_format}'
    plot_path = output_folder / filename
    fig.savefig(plot_path, dpi=plot_dpi, bbox_inches='tight')
    plt.close(fig)
    
    return plot_path
def plot_slope_distribution_diagnostic(
    modulus: np.ndarray,
    idx_center: int,
    exploration_range: int,
    n_iterations: int = 20,
    seed: int = 42,
    sample_type: str = 'unknown',
    test_name: str = 'unknown',
    type_name: str = 'unknown',
    output_path: Optional[str] = None,
    plot_format: str = 'png',
    plot_dpi: int = 300
):
    """
    Create diagnostic plot for modulus distribution analysis.
    
    Shows the histogram of sampled modulus values around a center point,
    with statistical markers (mean, median) and exploration range.
    
    Parameters
    ----------
    modulus : np.ndarray
        Modulus array (tangent moduli)
    idx_center : int
        Central index around which to explore
    exploration_range : int
        Number of indices to explore on each side of center
    n_iterations : int, optional
        Number of random samples to take (default: 20)
    seed : int, optional
        Random seed for reproducibility (default: 42)
    sample_type : str, optional
        Sample type for filename (default: 'unknown')
    test_name : str, optional
        Test name for filename (default: 'unknown')
    type_name : str, optional
        Type identifier for the plot (e.g., 'plateau', 'densification') (default: 'unknown')
    output_path : str, optional
        Output directory path (default: None, uses current directory)
    plot_format : str, optional
        Plot format ('png', 'pdf', etc.) (default: 'png')
    plot_dpi : int, optional
        Plot resolution (default: 300)
    """
    from metatextile_mechanalyzer.analysis.utils.modulus_utils import _compute_slope_distribution
    
    # Compute modulus distribution
    stats = _compute_slope_distribution(
        modulus, None, idx_center, exploration_range, n_iterations, seed
    )
    
    # Recompute samples for plotting (to get the list)
    samples = []
    full_len = len(modulus)
    np.random.seed(seed)
    for _ in range(n_iterations):
        shift = np.random.randint(-exploration_range, exploration_range + 1)
        sampled_idx = np.clip(idx_center + shift, 0, full_len - 1)
        samples.append(modulus[sampled_idx])
    
    if len(samples) == 0:
        print("No valid samples computed for diagnostic plot.")
        return
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Left plot: Modulus evolution with center and exploration range
    ax1.plot(modulus, 'b-', linewidth=2, label='Tangent Modulus')
    ax1.axvline(idx_center, color='r', linestyle='--', linewidth=2, 
                label=f'Center Index: {idx_center}')
    
    # Highlight exploration range
    idx_start = max(0, idx_center - exploration_range)
    idx_end = min(len(modulus)-1, idx_center + exploration_range)
    ax1.axvspan(idx_start, idx_end, alpha=0.2, color='orange', 
                label=f'Exploration Range (±{exploration_range} points)')
    
    ax1.scatter(idx_center, modulus[idx_center], color='red', s=100, zorder=5)
    ax1.set_xlabel('Index', fontsize=12)
    ax1.set_ylabel('Tangent Modulus (MPa)', fontsize=12)
    ax1.set_title('Tangent Modulus Evolution with Exploration Range', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right plot: Histogram of sampled moduli
    bins = np.linspace(min(samples), max(samples), 20)
    ax2.hist(samples, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', 
             label=f'Modulus Distribution (n={len(samples)})')
    
    # Add statistical markers
    ax2.axvline(stats['mean'], color='red', linestyle='-', linewidth=2, 
                label=f'Mean: {stats["mean"]:.2f}')
    ax2.axvline(stats['median'], color='green', linestyle='--', linewidth=2, 
                label=f'Median: {stats["median"]:.2f}')
    
    # Add std range
    if stats['std'] > 0:
        ax2.axvspan(stats['mean'] - stats['std'], stats['mean'] + stats['std'], 
                    alpha=0.2, color='red', label=f'±1 STD: {stats["std"]:.2f}')
    
    ax2.set_xlabel('Tangent Modulus (MPa)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Modulus Distribution Histogram', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Overall title
    fig.suptitle(f'Modulus Distribution Diagnostic\nCenter Index: {idx_center}, Exploration Range: {exploration_range}', 
                 fontsize=16)
    
    plt.tight_layout()
    
    # Save plot
    if output_path is None:
        output_folder = Path.cwd()
    else:
        output_folder = Path(output_path)
    
    filename = f'{sample_type}_{test_name}_modulus_distribution_diagnostic_{type_name}.{plot_format}'
    plot_path = output_folder / filename
    fig.savefig(plot_path, dpi=plot_dpi, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Diagnostic plot saved to: {plot_path}")
    return plot_path
