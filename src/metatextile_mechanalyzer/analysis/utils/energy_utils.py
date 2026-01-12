"""
Energy Analysis Utilities

General-purpose energy calculation functions for mechanical testing:
- Specific Energy Absorption (SEA)
- Volumetric energy density
- Energy absorption efficiency
- Related energy metrics

These utilities are used across multiple energy analysis modules.
"""

import numpy as np
from typing import Tuple

from .curve_analysis import compute_cumulative_integral


def compute_cumulative_energy_from_force_displacement(
    displacement: np.ndarray,
    force: np.ndarray,
) -> np.ndarray:
    """Compute cumulative energy curve from force-displacement data.

    Returns
    -------
    energy_j : np.ndarray
        Cumulative energy in joules (J) at each sample.

    Notes
    -----
    Units: N·mm / 1000 = J
    """
    cumulative_energy_n_mm = compute_cumulative_integral(displacement, force)
    return cumulative_energy_n_mm / 1000.0


def compute_SEA(
    displacement: np.ndarray,
    force: np.ndarray,
    mass: float
) -> Tuple[np.ndarray, float]:
    """
    Compute Specific Energy Absorption (SEA).
    
    SEA = Cumulative energy absorbed / mass
    Energy absorbed = integral of force over displacement
    
    Parameters
    ----------
    displacement : np.ndarray
        Displacement data (mm)
    force : np.ndarray
        Force data (N)
    mass : float
        Sample mass (g)
        
    Returns
    -------
    SEA_curve : np.ndarray
        SEA at each displacement point (J/g or kJ/kg)
    SEA_total : float
        Total SEA at maximum displacement
        
    Examples
    --------
    >>> displacement = np.linspace(0, 10, 100)  # mm
    >>> force = 100 * np.ones(100)  # N (constant force)
    >>> mass = 50  # g
    >>> SEA_curve, SEA_total = compute_SEA(displacement, force, mass)
    >>> # SEA_total ≈ (100 N * 10 mm / 1000) / 50 g = 0.02 J/g
    
    Notes
    -----
    - Units: Energy in J (N·mm / 1000), mass in g → SEA in J/g (= kJ/kg)
    - Higher SEA indicates better energy absorption capacity
    - Used for crashworthiness and impact protection analysis
    """
    # Compute cumulative energy (integral of F·dx)
    cumulative_energy = compute_cumulative_integral(displacement, force)
    
    # Convert to SEA (energy per unit mass)
    # Energy is in J (N·mm = mJ, so divide by 1000)
    # Mass is in g
    SEA_curve = (cumulative_energy / 1000.0) / mass  # J/g = kJ/kg
    
    SEA_total = SEA_curve[-1]
    
    return SEA_curve, SEA_total


def compute_volumetric_energy(
    strain: np.ndarray,
    stress: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Compute volumetric energy density (energy per unit volume).
    
    Volumetric energy = integral of stress over strain
    
    Parameters
    ----------
    strain : np.ndarray
        Strain data (mm/mm or dimensionless)
    stress : np.ndarray
        Stress data (MPa)
        
    Returns
    -------
    energy_density_curve : np.ndarray
        Volumetric energy at each strain point (MJ/m³)
    energy_density_total : float
        Total volumetric energy at maximum strain
        
    Examples
    --------
    >>> strain = np.linspace(0, 0.5, 100)
    >>> stress = 10 * strain  # Linear elastic (E = 10 MPa)
    >>> energy_curve, energy_total = compute_volumetric_energy(strain, stress)
    >>> # For linear case: energy_total ≈ 0.5 * max_stress * max_strain
    
    Notes
    -----
    - Units: MPa·strain = N/mm²·(mm/mm) = N/mm² = MJ/m³
    - Independent of sample geometry (intensive property)
    - Used for material comparison and optimization
    - Foundation for energy efficiency calculations
    
    See Also
    --------
    compute_SEA : Energy per unit mass
    compute_energy_efficiency : Ratio to ideal energy
    """
    # Compute cumulative energy density
    energy_density_curve = compute_cumulative_integral(strain, stress)
    
    energy_density_total = energy_density_curve[-1]
    
    return energy_density_curve, energy_density_total


def compute_energy_efficiency(
    strain: np.ndarray,
    stress: np.ndarray,
    energy_density: np.ndarray
) -> np.ndarray:
    """
    Compute energy absorption efficiency.
    
    Efficiency = Actual energy / Ideal energy
    Ideal energy = strain * stress (rectangular area under curve)
    
    Parameters
    ----------
    strain : np.ndarray
        Strain data
    stress : np.ndarray
        Stress data
    energy_density : np.ndarray
        Volumetric energy density (from compute_volumetric_energy)
        
    Returns
    -------
    efficiency : np.ndarray
        Energy absorption efficiency (0 to 1)
        
    Examples
    --------
    >>> # Perfect rectangular stress-strain (efficiency = 1)
    >>> strain = np.linspace(0, 0.5, 100)
    >>> stress = 10 * np.ones(100)
    >>> energy = compute_cumulative_integral(strain, stress)
    >>> eff = compute_energy_efficiency(strain, stress, energy)
    >>> # eff[-1] ≈ 1.0
    
    >>> # Linear elastic (efficiency ≈ 0.5)
    >>> strain = np.linspace(0, 0.5, 100)
    >>> stress = 20 * strain
    >>> energy = compute_cumulative_integral(strain, stress)
    >>> eff = compute_energy_efficiency(strain, stress, energy)
    >>> # eff[-1] ≈ 0.5
    
    Notes
    -----
    - Efficiency = 1.0 means rectangular (ideal) stress-strain curve
    - Lower values indicate more gradual loading
    - Typical cellular materials: 0.3 - 0.8
    - Higher efficiency = more uniform energy absorption
    - Clipped to [0, 1] range for physical validity
    
    See Also
    --------
    compute_volumetric_energy : Calculate energy density input
    """
    # Ideal energy (rectangular area)
    ideal_energy = strain * stress
    
    # Avoid division by zero with safer handling
    with np.errstate(divide='ignore', invalid='ignore'):
        efficiency = np.divide(
            energy_density,
            ideal_energy,
            out=np.zeros_like(energy_density),
            where=ideal_energy > 0
        )
    
    # Clip to [0, 1] range (shouldn't exceed 1 for physical systems)
    efficiency = np.clip(efficiency, 0, 1)
    
    return efficiency


def compute_total_energy_from_force_displacement(
    displacement: np.ndarray,
    force: np.ndarray
) -> float:
    """
    Compute total energy absorbed from force-displacement data.
    
    Total energy = integral of force over displacement
    
    Parameters
    ----------
    displacement : np.ndarray
        Displacement data (mm)
    force : np.ndarray
        Force data (N)
        
    Returns
    -------
    total_energy : float
        Total energy absorbed (J)
        
    Notes
    -----
    Units: N·mm / 1000 = J
    """
    energy_j = compute_cumulative_energy_from_force_displacement(displacement, force)
    total_energy = float(energy_j[-1]) if energy_j.size else 0.0
    
    return total_energy


def compute_total_energy_from_stress_strain(
    strain: np.ndarray,
    stress: np.ndarray
) -> float:
    """
    Compute total volumetric energy from stress-strain data.
    
    Total energy density = integral of stress over strain
    
    Parameters
    ----------
    strain : np.ndarray
        Strain data (mm/mm)
    stress : np.ndarray
        Stress data (MPa)
        
    Returns
    -------
    total_energy_density : float
        Total volumetric energy density (MJ/m³)
        
    Notes
    -----
    Units: MPa·strain = MJ/m³
    """
    energy_density_curve = compute_cumulative_integral(strain, stress)
    total_energy_density = energy_density_curve[-1]
    
    return total_energy_density
