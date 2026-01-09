"""
Tangent Modulus Computation Utilities

Functions for computing tangent modulus along stress-strain curves:
- Raw strategy: Iterative exploration around sampled points
- Filtered strategy: Polynomial smoothing and finite differences
- Comparison and validation tools

Note: For curve sampling, use sample_curve() from curve_analysis.py
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional


def _compute_slope_distribution(
    data1: np.ndarray,
    data2,
    idx_center: int,
    exploration_range: int,
    n_iterations: int = 20,
    seed: int = 42
) -> Dict[str, float]:
    """
    Core logic: Sample slopes/values around center point, compute distribution statistics.
    
    This is a private helper function for analyzing slope/value distributions
    around a central point to ensure robustness against outliers.
    
    Can work with either:
    1. Pre-computed modulus array (data1=modulus, data2 is ignored)
    2. Raw strain/stress data (data1=strain, data2=stress)
    
    Parameters
    ----------
    data1 : np.ndarray
        Either modulus array or strain array
    data2 : np.ndarray or None
        Stress array if data1 is strain, ignored if data1 is modulus
    idx_center : int
        Central index around which to explore
    exploration_range : int
        Number of indices to explore on each side of center
    n_iterations : int, optional
        Number of random samples to take (default: 20)
    seed : int, optional
        Random seed for reproducibility (default: 42)
    
    Returns
    -------
    stats : dict
        Dictionary with keys:
        - 'mean': Mean value
        - 'std': Standard deviation
        - 'median': Median value (robust to outliers)
        - 'n_slopes': Number of valid samples
    """
    samples = []
    
    # Detect input type
    if isinstance(data2, np.ndarray) and data2.shape == data1.shape:
        # Case 1: strain/stress arrays - compute slopes
        strain, stress = data1, data2
        full_len = len(strain)
        
        np.random.seed(seed)
        for _ in range(n_iterations):
            shift = np.random.randint(-exploration_range, exploration_range + 1)
            sampled_idx = np.clip(idx_center + shift, 0, full_len - 1)
            
            # Compute slope at this point
            if sampled_idx > 0 and sampled_idx < full_len - 1:
                slope = (stress[sampled_idx + 1] - stress[sampled_idx - 1]) / (strain[sampled_idx + 1] - strain[sampled_idx - 1])
            elif sampled_idx == 0 and full_len > 1:
                slope = (stress[1] - stress[0]) / (strain[1] - strain[0])
            elif sampled_idx == full_len - 1 and full_len > 1:
                slope = (stress[-1] - stress[-2]) / (strain[-1] - strain[-2])
            else:
                continue
                
            samples.append(slope)
    else:
        # Case 2: pre-computed modulus array - sample values
        modulus = data1
        full_len = len(modulus)
        
        np.random.seed(seed)
        for _ in range(n_iterations):
            shift = np.random.randint(-exploration_range, exploration_range + 1)
            sampled_idx = np.clip(idx_center + shift, 0, full_len - 1)
            samples.append(modulus[sampled_idx])
    
    # Return statistics
    if len(samples) == 0:
        return {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'n_slopes': 0}
    
    return {
        'mean': float(np.mean(samples)),
        'std': float(np.std(samples)),
        'median': float(np.median(samples)),
        'n_slopes': len(samples)
    }


def compute_tangent_modulus_raw(
    sampled_strain: np.ndarray,
    sampled_stress: np.ndarray,
    full_strain: np.ndarray,
    full_stress: np.ndarray,
    n_iterations: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute tangent modulus using raw data iterative exploration.
    Returns arrays equal in length to the input sampled data.
    
    The logic:
    1. Sampled points define the "intervals".
    2. We explore the full data within those intervals to find a statistical distribution of slopes.
    3. Uses _compute_slope_distribution() helper for robust slope computation.
    
    Parameters
    ----------
    sampled_strain : np.ndarray
        Sampled strain values (length N)
    sampled_stress : np.ndarray
        Sampled stress values (length N)
    full_strain : np.ndarray
        Full strain array 
    full_stress : np.ndarray
        Full stress array
    n_iterations : int, optional
        Number of iterations around each sampling point (default: 10)
    
    Returns
    -------
    modulus_mean : np.ndarray
        Mean tangent modulus (length N). 
        Last point copies second-to-last value.
    modulus_std : np.ndarray
        Standard deviation of tangent modulus (length N).
        Last point copies second-to-last value.
    
    Notes
    -----
    Uses the shared _compute_slope_distribution() helper for consistent
    slope computation across the codebase.
    """
    n_samples_total = len(sampled_strain)  # e.g., N = 102
    n_intervals = n_samples_total - 1       # Intervals = 101
    
    # Initialize arrays with Length N
    modulus_mean = np.zeros(n_samples_total)
    modulus_std = np.zeros(n_samples_total)
    
    # Truncate full data at max stress
    max_stress_idx = np.argmax(full_stress)
    full_strain_trunc = full_strain[:max_stress_idx + 1]
    full_stress_trunc = full_stress[:max_stress_idx + 1]
    
    # Loop over intervals between consecutive sampled points
    for i in range(n_intervals):
        strain_i = sampled_strain[i]
        strain_next = sampled_strain[i + 1]
        
        # Find corresponding indices in full data
        idx_i = np.argmin(np.abs(full_strain_trunc - strain_i))
        idx_next = np.argmin(np.abs(full_strain_trunc - strain_next))
        
        # Calculate exploration range (10% of points between)
        n_points_between = abs(idx_next - idx_i)
        exploration_range = max(1, int(0.1 * n_points_between))
        
        # Use center of interval for exploration
        center_idx = (idx_i + idx_next) // 2
        
        # USE HELPER FUNCTION
        stats = _compute_slope_distribution(
            full_strain_trunc, full_stress_trunc,
            center_idx, exploration_range, n_iterations, seed=42 + i
        )
        
        modulus_mean[i] = stats['mean']
        modulus_std[i] = stats['std']
 
    # Fill the last point (copy second-to-last value)
    # This ensures len(modulus) == len(sampled_strain)
    if n_samples_total > 1:
        modulus_mean[-1] = modulus_mean[-2]
        modulus_std[-1] = modulus_std[-2]
    
    return modulus_mean, modulus_std


def compute_tangent_modulus_filtered(
    sampled_strain: np.ndarray,
    sampled_stress: np.ndarray,
    full_strain: np.ndarray,
    full_stress: np.ndarray,
    poly_degree: int = 2,
    smoothing_factor: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes tangent modulus with the same length as the truncated sampled data.
    Calculate the tangent modulus by subdiving consecutive sampled info points.
    """
    
    # 1. Determine Cutoff (Max Stress from FULL data)
    max_stress_idx = np.argmax(full_stress)
    strain_cutoff = full_strain[max_stress_idx]
    
    # 2. Truncate SAMPLED data
    mask = sampled_strain <= strain_cutoff
    sampled_strain_trunc = sampled_strain[mask]
    sampled_stress_trunc = sampled_stress[mask]
    """
    if len(sampled_strain_trunc) < poly_degree + 1:
        raise ValueError("Not enough points after truncation.")

    # 3. Fit Spline
    spline_degree = min(poly_degree, 5)
    
    if smoothing_factor is None:
        stress_diff = np.diff(sampled_stress_trunc)
        noise_estimate = np.std(stress_diff) / np.sqrt(2)
        smoothing_factor = len(sampled_strain_trunc) * (noise_estimate ** 2)
    
    spline = UnivariateSpline(sampled_strain_trunc, sampled_stress_trunc, 
                              k=spline_degree, s=smoothing_factor)
    
    # 4. Evaluate Smoothed Curve
    smoothed_stress = spline(sampled_strain_trunc)
    """
    # 5. Compute Tangent Modulus using np.gradient
    # np.gradient computes the derivative of stress with respect to strain.
    # It returns an array of the SAME shape as the input.
    # For the last point, it calculates the slope using the backward difference.
    modulus_filtered = np.gradient(sampled_stress_trunc, sampled_strain_trunc)
    
    return modulus_filtered


def compare_tangent_modulus_strategies(
    strain_raw: np.ndarray,
    modulus_raw: np.ndarray,
    strain_filtered: np.ndarray,
    modulus_filtered: np.ndarray
) -> Dict[str, float]:
    """
    Compare raw and filtered tangent modulus strategies.
    
    Computes deviation metrics between the two approaches.
    
    Parameters
    ----------
    strain_raw : np.ndarray
        Strain points from raw strategy
    modulus_raw : np.ndarray
        Tangent modulus from raw strategy
    strain_filtered : np.ndarray
        Strain points from filtered strategy
    modulus_filtered : np.ndarray
        Tangent modulus from filtered strategy
    
    Returns
    -------
    comparison : dict
        Dictionary with comparison metrics:
        - mean_absolute_deviation: Mean |E_raw - E_filtered|
        - mean_relative_deviation: Mean |E_raw - E_filtered| / E_raw
        - max_deviation: Max |E_raw - E_filtered|
        - correlation: Pearson correlation coefficient
        
    Examples
    --------
    >>> metrics = compare_tangent_modulus_strategies(
    ...     strain_raw, E_raw, strain_filt, E_filt
    ... )
    >>> print(f"Correlation: {metrics['correlation']:.3f}")
    """
    # Interpolate filtered values to raw strain points for comparison
    modulus_filtered_interp = np.interp(strain_raw, strain_filtered, modulus_filtered)
    
    # Compute deviations
    abs_deviation = np.abs(modulus_raw - modulus_filtered_interp)
    rel_deviation = abs_deviation / (np.abs(modulus_raw) + 1e-10)  # Avoid division by zero
    
    # Correlation
    correlation = np.corrcoef(modulus_raw, modulus_filtered_interp)[0, 1]
    
    comparison = {
        'mean_absolute_deviation': np.mean(abs_deviation),
        'mean_relative_deviation': np.mean(rel_deviation),
        'max_deviation': np.max(abs_deviation),
        'correlation': correlation,
        'rmse': np.sqrt(np.mean(abs_deviation**2))
    }
    
    return comparison


def interpolate_tangent_modulus_at_strain(
    strain_refs: np.ndarray,
    modulus: np.ndarray,
    target_strain: float
) -> float:
    """
    Interpolate tangent modulus at a specific strain value.
    
    Parameters
    ----------
    strain_refs : np.ndarray
        Reference strain points
    modulus : np.ndarray
        Tangent modulus values
    target_strain : float
        Strain at which to interpolate
    
    Returns
    -------
    modulus_at_strain : float
        Interpolated tangent modulus
    
    Examples
    --------
    >>> E_at_yield = interpolate_tangent_modulus_at_strain(
    ...     strain_refs, modulus, yield_strain
    ... )
    """
    return np.interp(target_strain, strain_refs, modulus)
