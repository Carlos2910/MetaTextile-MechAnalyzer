"""
Analysis Utilities Module

Common utility functions for configuration management, output handling,
curve analysis, and integration.
"""

# Only import existing modules for now
# TODO: Implement data_extraction.py when needed

# from .data_extraction import (
#     extract_roi,
#     calculate_stress,
#     calculate_tangent_modulus,
#     smooth_data
# )

# from .curve_analysis import (
#     find_inflection_point,
#     detect_plateau,
#     find_peak,
#     detect_yield_point
# )

# from .integration import (
#     integrate_curve,
#     calculate_hysteresis_area
# )

# Core imports (centralized utilities)
from metatextile_mechanalyzer.core.sample_metadata import (
    GetSampleMetadata,
    AddSampleMetadataProperty,
    SaveNewProperty,
    GetSampleTypePalette,
    GetAllSampleTypePalettes
)

# Configuration utilities
from .config_utils import (
    GetSampleTypes,
    GetData,
    GetColumnMappings,
    GetTestTypes,
    GetOutputFolder
)

from .output_utils import (
    create_output_structure,
    create_analysis_output_folder,
    get_analysis_output_folder,
    save_figure
)

from .plot_utils import (
    create_statistical_plots,
    create_comparative_XY_plot
)

from .impact_utils import (
    ImpactTestId,
    ImpactAnchorDetectionParams,
    ImpactAnchors,
    parse_impact_test_id_from_filename,
    group_impact_data_by_energy,
    resolve_force_stability_band,
    detect_impact_anchors,
)

__all__ = [
    # Data extraction (TODO: implement)
    # 'extract_roi',
    # 'calculate_stress',
    # 'calculate_tangent_modulus',
    # 'smooth_data',
    # Curve analysis (TODO: implement)
    # 'find_inflection_point',
    # 'detect_plateau',
    # 'find_peak',
    # 'detect_yield_point',
    # Integration (TODO: implement)
    # 'integrate_curve',
    # 'calculate_hysteresis_area',
    # Configuration
    'GetSampleTypes',
    'GetData',
    'GetSampleMetadata',
    'AddSampleMetadataProperty',
    'SaveNewProperty',
    'GetSampleTypePalette',
    'GetAllSampleTypePalettes',
    'GetColumnMappings',
    'GetTestTypes',
    'GetOutputFolder',
    # Output management
    'create_output_structure',
    'create_analysis_output_folder',
    'get_analysis_output_folder',
    'save_figure',
    # Plotting utilities
    'create_statistical_plots',
    'create_comparative_XY_plot',
    # Impact helpers
    'ImpactTestId',
    'ImpactAnchorDetectionParams',
    'ImpactAnchors',
    'parse_impact_test_id_from_filename',
    'group_impact_data_by_energy',
    'resolve_force_stability_band',
    'detect_impact_anchors',
]
