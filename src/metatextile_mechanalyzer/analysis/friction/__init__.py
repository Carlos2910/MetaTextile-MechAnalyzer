"""
Friction and Damping Analysis Module

This module contains methods for analyzing friction and damping behavior from
cyclic tests including:
- Specific Damping Capacity (SDC)
- Energy dissipation per cycle
- Friction coefficient evolution
- Cyclic degradation analysis

Main entry point:
    run_friction_analysis() - Complete friction analysis orchestrator
"""

from .friction_analysis import (
    run_friction_analysis
)

from .run_friction_analysis import run_all_friction_analyses

__all__ = [
    'run_friction_analysis'
]

