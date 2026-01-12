"""Impact Analysis Module

This package hosts Phase 2 analyses for Impact tests.

Planned metric groups (see "Impact Analysis Metrics Report: PBAM A.md"):
- Energy Dissipation Metrics
- Force and Structural Efficiency Metrics
- Kinematic and Rebound Metrics

Entry point:
- impact_analysis.py (sub-orchestrator) providing run_all_impact_analyses().
"""

from .impact_analysis import (
    run_all_impact_analyses,
    run_energy_dissipation_metrics,
    run_force_and_efficiency_metrics,
    run_kinematic_metrics,
)

__all__ = [
    'run_all_impact_analyses',
    'run_energy_dissipation_metrics',
    'run_force_and_efficiency_metrics',
    'run_kinematic_metrics',
]
