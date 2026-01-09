"""
Core utilities for textile data analysis.

This module provides core functionality for:
- Sample metadata management
- JSON file operations
- Material configuration
- Palette/color management
- Sample name parsing
"""

from .json_utils import load_json, save_json
from .sample_metadata import (
    SampleMetadata,
    SampleDatabase,
    ArchitectureType,
    FabricationType,
    load_sample_database,
    GetSampleMetadata,
    AddSampleMetadataProperty,
    SaveNewProperty,
    GetSampleTypePalette,
    GetSampleTypeRepresentativeColor,
    GetAllSampleTypePalettes
)

__all__ = [
    # JSON utilities
    "load_json",
    "save_json",
    # Sample metadata classes
    "SampleMetadata",
    "SampleDatabase",
    "ArchitectureType",
    "FabricationType",
    # Sample metadata functions
    "load_sample_database",
    "GetSampleMetadata",
    "AddSampleMetadataProperty",
    "SaveNewProperty",
    "GetSampleTypePalette",
    "GetSampleTypeRepresentativeColor",
    "GetAllSampleTypePalettes"
]
