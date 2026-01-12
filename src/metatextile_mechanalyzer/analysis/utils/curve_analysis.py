"""
Curve Analysis Utilities

Functions for detecting features in stress-strain curves:
- Inflection points (jamming transitions)
- Plateaus (constant-force regions)
- Peaks (maximum stress)
- Yield points
- Curve sampling
"""

import numpy as np
from typing import Tuple, Optional, Dict
from scipy.optimize import curve_fit
from pathlib import Path
from metatextile_mechanalyzer.analysis.utils.modulus_utils import _compute_slope_distribution


def sample_curve(
    x: np.ndarray,
    y: np.ndarray,
    n_samples: int = 100
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample curve at n_samples + 2 points.
    
    General-purpose curve sampling function that works for any x-y data.
    For stress-strain curves, x=strain and y=stress.
    
    Guarantees:
    1. Index 0 is the first point.
    2. Index -1 is the max y point.
    3. Intermediate points are interpolated via nearest neighbor.
    
    Parameters
    ----------
    x : np.ndarray
        Independent variable (e.g., strain, time, position)
    y : np.ndarray
        Dependent variable (e.g., stress, force, displacement)
    n_samples : int
        Number of intermediate samples (default: 100)
        Total output points will be n_samples + 2
    
    Returns
    -------
    x_sampled : np.ndarray
        Sampled x values (length n_samples + 2)
    y_sampled : np.ndarray
        Sampled y values (length n_samples + 2)
    sampling_indices : np.ndarray
        Indices of sampled points in original arrays
    
    Examples
    --------
    >>> strain, stress = load_data()
    >>> sampled_strain, sampled_stress, indices = sample_curve(strain, stress, n_samples=100)
    """
    # 1. Truncate at max y value
    max_y_idx = np.argmax(y)
    x_trunc = x[:max_y_idx + 1]
    y_trunc = y[:max_y_idx + 1]
    
    n_points = len(x_trunc)
    
    # Validation
    if n_points < n_samples + 2:
        raise ValueError(f"Not enough points. Need {n_samples + 2}, have {n_points}.")
    
    # 2. Define target x values
    # We want exactly n_samples+2 points distributed from start to end
    target_x = np.linspace(x_trunc[0], x_trunc[-1], n_samples + 2)
    
    # 3. Find indices (Optimized method)
    # searchsorted finds the insertion index to maintain order (O(log N))
    # This replaces the slow list comprehension
    idx_right = np.searchsorted(x_trunc, target_x, side="left")
    
    # Handle edge cases where searchsorted might go out of bounds
    idx_right = np.clip(idx_right, 1, n_points - 1)
    idx_left = idx_right - 1
    
    # Compare neighbors to find the true nearest point
    dist_left = np.abs(target_x - x_trunc[idx_left])
    dist_right = np.abs(target_x - x_trunc[idx_right])
    
    sampling_indices = np.where(dist_left < dist_right, idx_left, idx_right)
    
    # --- CRITICAL STEP: FORCE ENDPOINTS ---
    # We explicitly overwrite the first and last indices to be safe.
    # This guarantees the user requirement regardless of interpolation math.
    sampling_indices[0] = 0
    sampling_indices[-1] = n_points - 1
    
    # 4. Extract data
    x_sampled = x_trunc[sampling_indices]
    y_sampled = y_trunc[sampling_indices]
    
    return x_sampled, y_sampled, sampling_indices


def detect_yield_point(
    strain: np.ndarray,
    stress: np.ndarray,
    effective_modulus: float,
    em_start: float,
    full_strain: np.ndarray,
    full_stress: np.ndarray,
    offset: float = 0.002
) -> Tuple[float, float, Dict]:
    """
    Detect yield point using the Raw Strain Data as the Master Grid.
    
    This method combines the stability of the smoothed/sampled curve with 
    the precision of the raw dataset.
    
    Logic:
    1. Calculate anchors (Stress @ Start) using the smoothed 'stress' array 
       (robust against noise).
    2. Define the Master Grid as the subset of 'full_strain' where 
       strain >= em_start + offset.
    3. Project the smoothed stress onto this Master Grid (creating a 
       noise-free curve at high resolution).
    4. Project the offset line onto this same Master Grid.
    5. Find the geometric intersection.
    6. Correlate back to the raw 'full_stress' to report the physical data point.

    Parameters
    ----------
    strain, stress : np.ndarray
        Smoothed/Downsampled data (used for global curve shape).
    effective_modulus : float
        Slope of the elastic region.
    em_start : float
        Strain value where the modulus calculation started.
    full_strain, full_stress : np.ndarray
        Raw, high-resolution data (used as the grid).
    offset : float
        Strain offset (default 0.002).

    Returns
    -------
    yield_strain : float
        The raw strain value closest to the intersection.
    yield_stress : float
        The raw stress value at that strain.
    """

    # 1. ROBUST ANCHOR
    # Calculate stress at em_start using the SMOOTHED data to avoid picking a noise spike.
    stress_at_start = np.interp(em_start, strain, stress)

    # 2. DEFINE OFFSET THRESHOLD
    # The mathematical start of the line
    offset_start_value = em_start + offset

    # 3. CREATE MASTER GRID (FROM RAW DATA)
    # We slice the full_strain array to only include valid points for the offset line.
    # This automatically sets the resolution to match your machine's recording rate.
    mask = full_strain >= offset_start_value
    
    if not np.any(mask):
        raise ValueError(f"No raw data points found after strain {offset_start_value:.4f}")
        
    # This is your "Master Grid"
    master_strain = full_strain[mask]
    
    # We also keep the raw stress for the final lookup/correlation
    master_raw_stress = full_stress[mask]

    # 4. PROJECT SMOOTHED CURVE ONTO MASTER GRID
    # We map the global behavior (strain, stress) onto the high-res grid.
    # This creates a "clean" curve with the same density as the raw data.
    smooth_stress_on_grid = np.interp(master_strain, strain, stress)

    # 5. CREATE OFFSET LINE ON MASTER GRID
    # σ = σ_start + E * (ε_grid - ε_offset_start)
    offset_line_on_grid = stress_at_start + effective_modulus * (master_strain - offset_start_value)

    # 6. FIND INTERSECTION
    # Logic: Elastic (Curve > Line) -> Plastic (Curve < Line)
    # We compare the SMOOTHED projected curve vs the LINE
    diff = smooth_stress_on_grid - offset_line_on_grid
    
    below_line_indices = np.where(diff < 0)[0]

    if len(below_line_indices) > 0:
        idx_cross = below_line_indices[0]
        
        # 7. CORRELATE TO RAW DATA
        # Since 'master_strain' IS the raw data (masked), we can directly 
        # return the values at this index.
        
        # Option A: Return the first point that crossed (Conservative)
        yield_strain = master_strain[idx_cross]
        yield_stress = master_raw_stress[idx_cross]
        
        # Option B (Optional): Refine slightly by checking if the previous point 
        # was closer to the intersection. But for high-res raw data, 
        # Option A is usually sufficient and corresponds to a real file record.
        
    else:
        # No intersection found (curve never yielded)
        yield_strain = master_strain[-1]
        yield_stress = master_raw_stress[-1]
        idx_cross = len(master_strain) - 1

    # 8. METADATA
    info = {
        'em_start_stress': stress_at_start,
        'offset_start_strain': offset_start_value,
        'intersection_index': idx_cross,
        # Useful for plotting verification
        'plotting_grid_strain': master_strain,
        'plotting_smooth_stress': smooth_stress_on_grid,
        'plotting_line_stress': offset_line_on_grid
    }

    return yield_strain, yield_stress, info


def fit_power_law(
    x: np.ndarray,
    y: np.ndarray,
    bounds: Optional[Tuple[Tuple, Tuple]] = None
) -> Tuple[float, float, float]:
    """
    Fit power law: y = C * x^n
    
    Used for Gibson-Ashby analysis: E*/E_s = C * (ρ*/ρ_s)^n
    
    Parameters
    ----------
    x : np.ndarray
        Independent variable (e.g., relative density)
    y : np.ndarray
        Dependent variable (e.g., relative modulus)
    bounds : tuple of tuples, optional
        Bounds for (C, n) parameters
        
    Returns
    -------
    C : float
        Coefficient
    n : float
        Exponent
    r_squared : float
        Coefficient of determination
        
    Notes
    -----
    For cellular materials:
    - n ≈ 2: bending-dominated (mechanism)
    - n ≈ 1: stretching-dominated (structure)
    """
    def power_law(x, C, n):
        return C * x**n
    
    # Initial guess
    p0 = [1.0, 2.0]
    
    try:
        popt, _ = curve_fit(power_law, x, y, p0=p0, bounds=bounds if bounds else (-np.inf, np.inf))
        C, n = popt
        
        # Calculate R²
        y_pred = power_law(x, C, n)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
    except Exception as e:
        # Fit failed, use log-space linear regression
        log_x = np.log10(x)
        log_y = np.log10(y)
        
        n, log_C = np.polyfit(log_x, log_y, 1)
        C = 10**log_C
        
        # Calculate R²
        y_pred = C * x**n
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot)
    
    return C, n, r_squared


def detect_jamming(
    strain: np.ndarray,
    stress: np.ndarray,
    modulus: np.ndarray,
    strain_yield: float,
    diagnostic_folder: Optional[Path] = None,
    sample_type: str = 'unknown',
    test_name: str = 'unknown'
) -> Dict[str, float]:
    """
    Detect jamming strain using two rigorous physical methods.
    
    Method 1 - Energy Efficiency to extract end of plateau:
        Jamming = strain at maximum energy absorption efficiency
        η(ε) = W(ε) / σ(ε) where W(ε) = ∫₀^ε σ dε
        
    Method 2 - Geometric Intersection to extract jamming strain:
        Jamming = intersection of plateau line and densification line
    """

    from metatextile_mechanalyzer.analysis.utils.energy_utils import compute_volumetric_energy
    from metatextile_mechanalyzer.analysis.utils.energy_utils import compute_energy_efficiency
    
    # Initialize result with defaults
    result = {
        'plateau_middle_strain': 0.0,
        'plateau_end_strain': 0.0,
        'jamming_strain': strain[-1],
        'plateau_modulus': 0.0,
        'densification_strain': 0.0,
        'densification_modulus': 0.0,
        'success': False
    }
    
    # 1. Slice to valid region (after yield, to end)
    idx_yield = np.searchsorted(strain, strain_yield)
    if idx_yield >= len(strain) - 10:
        # Not enough data after yield
        return result
    
    s_valid = strain[idx_yield:]
    sigma_valid = stress[idx_yield:]
    idX_end_plateau = strain[-1]
    
    # =========================================================================
    # Get plateau ending strain
    # =========================================================================
    try:
        # Use existing energy calculation function
        energy_curve, energy_total = compute_volumetric_energy(s_valid, sigma_valid)
        efficiency = compute_energy_efficiency(s_valid, sigma_valid, energy_curve)
        idx_max_eff = np.argmax(efficiency)
        plateau_end_s = s_valid[idx_max_eff]
        result['plateau_end_strain'] = float(plateau_end_s)
        idX_end_plateau = idx_max_eff + idx_yield  # Global index
    except Exception as e:
        print(f"Warning: Energy efficiency method failed: {e}")
        # Keep default value

    # =========================================================================
    # Plateau modulus extraction (middle of plateau region, robust to outliers)
    # =========================================================================
    try:
        idx_plateau_start = idx_yield
        idx_plateau_end = int(idX_end_plateau)
        if idx_plateau_end <= idx_plateau_start:
            idx_plateau_end = idx_plateau_start + 1
        middle_plateau_idx = idx_plateau_start + (idx_plateau_end - idx_plateau_start) // 2
        # Plateau point: Middle of the range between yield and energy-detected jamming
        result['plateau_middle_strain'] = float(strain[middle_plateau_idx])

        # Use _compute_slope_distribution to get robust modulus
        exploration_range = max(2, (idx_plateau_end - idx_plateau_start) // 10)
        from metatextile_mechanalyzer.analysis.utils.modulus_utils import _compute_slope_distribution
        stats_plateau = _compute_slope_distribution(modulus, None, middle_plateau_idx, exploration_range)
        # Use median as robust estimator
        plateau_modulus = stats_plateau['median']
        # Optionally, check if it's an outlier compared to mean/std
        if abs(plateau_modulus - stats_plateau['mean']) > 2 * stats_plateau['std']:
            # Outlier detected, fallback to mean
            plateau_modulus = stats_plateau['mean']
        result['plateau_modulus'] = float(plateau_modulus)
    except Exception as e:
        print(f"Warning: Plateau modulus extraction failed: {e}")
        # Keep default value
    
    # =========================================================================
    # Get Jamming using Geometric Intersection Method
    # =========================================================================
    try:
        # Safety: Ensure idX_end_plateau is a valid integer index for slicing
        # If Method A failed or wasn't run, default to end of array
        if isinstance(idX_end_plateau, float):
            current_jam_idx = len(strain) - 1
        else:
            current_jam_idx = idX_end_plateau

        # 1. Define Point Locations
        # Densification point: Last 10% of region from end_plateau_strain to end
        middle_plateau_idx = idx_yield + (current_jam_idx - idx_yield) // 2

        # Densification region: from current_jam_idx to end
        densif_region_len = len(strain) - current_jam_idx
        densif_offset = max(int(densif_region_len * 0.9), 1)  # last 10% of region
        densif_idx = current_jam_idx + densif_offset
        if densif_idx >= len(strain):
            densif_idx = len(strain) - 1
        result['densification_strain'] = float(strain[densif_idx])

        # 2. Get densification modulus robustly
        exploration_range_dens = max(2, (len(strain) - current_jam_idx) // 10)
        from metatextile_mechanalyzer.analysis.utils.modulus_utils import _compute_slope_distribution
        stats_dens = _compute_slope_distribution(modulus, None, densif_idx, exploration_range_dens)
        densification_modulus = stats_dens['median']
        if abs(densification_modulus - stats_dens['mean']) > 2 * stats_dens['std']:
            densification_modulus = stats_dens['mean']
        result['densification_modulus'] = float(densification_modulus)

        # Diagnostic plots for slope distributions
        if diagnostic_folder is not None:
            from metatextile_mechanalyzer.analysis.utils.diagnostic_plots_utils import plot_slope_distribution_diagnostic
            # Plot for plateau modulus
            plot_slope_distribution_diagnostic(
                modulus, middle_plateau_idx, exploration_range,
                sample_type=sample_type, test_name=test_name,
                type_name='plateau',
                output_path=diagnostic_folder
            )
            # Plot for densification modulus
            plot_slope_distribution_diagnostic(
                modulus, densif_idx, exploration_range_dens,
                sample_type=sample_type, test_name=test_name,
                type_name='densification',
                output_path=diagnostic_folder
            )

        # 3. Get necessary info to compute intersection
        m_plat = result['plateau_modulus']
        m_dens = result['densification_modulus']
        x_plat = strain[middle_plateau_idx]
        y_plat = stress[middle_plateau_idx]
        x_dens = strain[densif_idx]
        y_dens = stress[densif_idx]

        # 4. Calculate Y-Intercepts (b = y - mx)
        b_plat = y_plat - (m_plat * x_plat)
        b_dens = y_dens - (m_dens * x_dens)

        # 5. Solve Intersection: m1*x + b1 = m2*x + b2
        if abs(m_plat - m_dens) > 1e-6:
            x_intersect = (b_dens - b_plat) / (m_plat - m_dens)
            if strain_yield < x_intersect <= strain[-1]:
                result['jamming_strain'] = float(x_intersect)
                result['success'] = True
            else:
                raise ValueError(f"Geometric intersection out of bounds: {x_intersect:.4f}")
        else:
            raise ValueError("Plateau and densification lines are parallel; no intersection.")
        result
        
    except Exception as e:
        print(f"Warning: Geometric intersection method failed: {e}")
    
    return result


def _detect_braided_regimes_data(
    strain: np.ndarray,
    stress: np.ndarray,
    modulus: np.ndarray, 
    strain_yield: float, 
    E_eff: float,
    full_strain_for_mapping: np.ndarray,
    diagnostic_folder: Optional[Path] = None,
    sample_type: str = 'unknown',
    test_name: str = 'unknown'
) -> Tuple[float, float, float]:
    """
    Detect plateau start, end and jamming strain for braided structures.
    Get also the plateau and densification moduli.
    
    Notes
    -----
    - Plateau Start: Stiffness threshold method (< 75% of E_eff)
    - Jamming: Rigorous physical methods (energy efficiency + geometric)
    """
    
    # Plateau start detection (unchanged - uses stiffness threshold)
    start_idx = np.searchsorted(strain, strain_yield)
    
    # A. Find Plateau Start (Drop < 75%)
    threshold_drop = 0.75 * E_eff
    drop_candidates = np.where(modulus[start_idx:] < threshold_drop)[0]
    
    if len(drop_candidates) > 0:
        plateau_idx = start_idx + drop_candidates[0]
        plat_start_s = strain[plateau_idx]

    results = {}
    results['plateau_start_strain'] = float(plat_start_s)

    results_ = detect_jamming(
        strain, stress, modulus, strain_yield,
        diagnostic_folder=diagnostic_folder,
        sample_type=sample_type,
        test_name=test_name
    )
    plateau_end_s = results_['plateau_end_strain']
    jamming_s = results_['jamming_strain']
    idx_plat = (np.abs(full_strain_for_mapping - plateau_end_s)).argmin()
    plateau_end_strain = float(full_strain_for_mapping[idx_plat])
    idx_jamming = (np.abs(full_strain_for_mapping - jamming_s)).argmin()
    jamming_strain = float(full_strain_for_mapping[idx_jamming])
    results_['plateau_end_strain'] = plateau_end_strain
    results_['jamming_strain'] = jamming_strain
    results.update(results_)

    results['max_strain'] = float(full_strain_for_mapping[-1])
        
    return results

def compute_relative_density(
    volume: float,
    equivalent_area: float,
    initial_height: float,
    strain: float
) -> float:
    """
    Compute relative density at a given strain.
    
    Assumes incompressible material (constant volume).
    
    Parameters
    ----------
    volume : float
        Sample volume (mm³)
    equivalent_area : float
        Equivalent cross-sectional area (mm²)
    initial_height : float
        Initial sample height (mm)
    strain : float
        Axial strain (mm/mm)
    
    Returns
    -------
    relative_density : float
        Relative density at given strain
    
    Examples
    --------
    >>> rho_star = compute_relative_density(
    ...     volume=1000, equivalent_area=100, 
    ...     initial_height=10, strain=0.5
    ... )
    
    Notes
    -----
    ρ* = V / (A × h)
    where h = h₀ × (1 - ε)
    
    Assuming volume is constant (incompressible):
    ρ*(ε) = V / (A × h₀ × (1 - ε))
    """
    current_height = initial_height * (1 - strain)
    
    if current_height <= 0:
        raise ValueError(f"Invalid strain {strain}: results in zero or negative height")
    
    relative_density = volume / (equivalent_area * current_height)
    
    return relative_density


def compute_stress_from_force(force: np.ndarray, equivalent_area: float) -> np.ndarray:
    """
    Convert normalized force to stress.
    
    General-purpose utility for converting force measurements to stress
    given a cross-sectional area.
    
    Parameters
    ----------
    force : np.ndarray
        Normalized force values (N)
    equivalent_area : float
        Equivalent cross-sectional area (mm²)
    
    Returns
    -------
    stress : np.ndarray
        Stress values (MPa = N/mm²)
        
    Examples
    --------
    >>> force = np.array([10, 20, 30])  # N
    >>> area = 100  # mm²
    >>> stress = compute_stress_from_force(force, area)
    >>> print(stress)  # [0.1, 0.2, 0.3] MPa
    """
    return force / equivalent_area


def compute_cumulative_integral(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute cumulative integral (area under curve) at each point.
    
    Uses trapezoidal rule to calculate the cumulative area from the start
    to each point along the curve. This is a general-purpose integration
    function useful for energy calculations and other cumulative metrics.
    
    Parameters
    ----------
    x : np.ndarray
        X-axis data (e.g., displacement, strain, time)
    y : np.ndarray
        Y-axis data (e.g., force, stress, power)
    
    Returns
    -------
    cumulative_area : np.ndarray
        Cumulative integral at each x position (same length as input)
        
    Examples
    --------
    >>> # Simple linear case
    >>> x = np.array([0, 1, 2, 3])
    >>> y = np.array([0, 2, 4, 6])
    >>> area = compute_cumulative_integral(x, y)
    >>> # area ≈ [0, 1, 4, 9]
    
    >>> # Energy absorption from force-displacement
    >>> displacement = np.linspace(0, 10, 100)  # mm
    >>> force = 100 * np.sin(displacement / 5)  # N
    >>> energy = compute_cumulative_integral(displacement, force)
    >>> total_energy = energy[-1]  # Total energy absorbed
    
    Notes
    -----
    - First value is always 0 (no area at start)
    - Uses np.trapz for numerical integration (trapezoidal rule)
    - Resolution matches input data resolution
    - Handles non-uniform spacing in x
    
    Applications
    ------------
    - Energy absorption: ∫F·dx or ∫σ·dε
    - Work done: ∫P·dt
    - Distance traveled: ∫v·dt
    - Any cumulative quantity
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = int(min(x.size, y.size))
    if n <= 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([0.0], dtype=float)

    dx = np.diff(x[:n])
    avg_y = 0.5 * (y[:n][1:] + y[:n][:-1])
    cumulative_area = np.empty(n, dtype=float)
    cumulative_area[0] = 0.0
    cumulative_area[1:] = np.cumsum(avg_y * dx)
    return cumulative_area


