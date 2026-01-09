"""
Energy and Recovery Analysis Module

This module contains methods for analyzing energy-related mechanical properties:
- Energy absorption (SEA, volumetric energy)
- Cushion curves

Main Functions:
- run_energy_and_recovery_analysis: Sub-orchestrator for all energy analyses
- run_absorption_analysis: Specific energy absorption analysis
"""

from .run_energy_and_recovery_analysis import (
    run_all_energy_analyses,
    run_absorption_analysis
)

from .absorption_analysis import (
    analyze_single_test,
    analyze_sample_type,
    run_absorption_analysis as absorption_main
)

# Import energy utilities for convenience
from metatextile_mechanalyzer.analysis.utils.energy_utils import (
    compute_SEA,
    compute_volumetric_energy,
    compute_energy_efficiency
)

__all__ = [
    'run_all_energy_analyses',
    'run_absorption_analysis',
    'compute_SEA',
    'compute_volumetric_energy',
    'compute_energy_efficiency',
    'analyze_single_test',
    'analyze_sample_type',
    'absorption_main',
]
