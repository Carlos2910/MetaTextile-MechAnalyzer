#!/usr/bin/env python3
"""
Sample metadata configuration system.

This module defines metadata for textile samples including geometry,
architecture type, and material composition.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Literal, Any, Tuple
from enum import Enum
import json
from pathlib import Path


class ArchitectureType(Enum):
    """Type of textile architecture."""
    UNIT_CELL = "unit_cell"
    ARCHITECTED = "architected"


class FabricationType(Enum):
    """Type of fabrication method."""
    BRAIDED = "braided"
    LATTICE = "lattice"
    WOVEN = "woven"
    KNITTED = "knitted"


@dataclass
class SampleMetadata:
    """Streamlined metadata for a textile sample.
    
    Predefined defaults:
        - material_name: "Nitinol"
        - diameter: 5.0 mm
        - fiber_radius: 0.2 mm
    
    Attributes:
        sample_id: Unique sample identifier (e.g., "W6_100-#1", "AW12-2x2_150-#3")
        material_name: Material reference (default: "Nitinol")
        
        # Architecture (extracted from sample name)
        architecture_type: Unit cell or architected structure
        fabrication_type: Braided or lattice
        
        # Geometric properties (mm, g)
        height: Sample height (from results.xlsx: "Height (distance between plates)")
        diameter: Sample diameter (predefined: 5.0 mm)
        equivalent_area: Cross-sectional area (auto-calculated)
        volume: Total sample volume (auto-calculated)
        mass: Sample mass (if available)
        
        # Fiber/Structure properties (extracted from sample name)
        num_fibers: Total number of fibers
        fiber_radius: Individual fiber radius (predefined: 0.2 mm)
        fiber_gap: Gap between fibers (from sample name)
        braid_angle: Braid angle in degrees (if applicable)
        
        # Mechanical properties (from results.xlsx)
        effective_modulus: E_init from "elastic_modulus 1 (N/mm2)"
        relative_density: ρ*/ρ_s (auto-calculated)
        
        # Test-specific
        test_types: List of test types performed on this sample
        notes: Additional notes (from sample name parser)
        custom_properties: Additional properties (stiffness_initial, measured_height)
    """
    # Identification
    sample_id: str
    material_name: str = "Nitinol"  # Predefined default
    
    # Architecture (extracted from sample name)
    architecture_type: ArchitectureType = ArchitectureType.UNIT_CELL
    fabrication_type: FabricationType = FabricationType.BRAIDED
    
    # Geometric properties (all dimensions in mm, mass in g)
    height: Optional[float] = None  # From results.xlsx
    diameter: float = 5.0  # Predefined default
    equivalent_area: Optional[float] = None  # Auto-calculated
    volume: Optional[float] = None  # Auto-calculated
    mass: Optional[float] = None  # If available
    
    # Fiber/Structure properties (extracted from sample name)
    num_fibers: Optional[int] = None
    fiber_radius: float = 0.2  # Predefined default (mm)
    fiber_gap: Optional[float] = None  # From sample name (mm)
    braid_angle: Optional[float] = None  # If applicable (degrees)

    # Unit cell repetitions (from PxU in sample name)
    unit_cells_x: Optional[int] = None  # P in PxU (defaults to 1 if not provided)
    unit_cells_y: Optional[int] = None  # U in PxU (defaults to 1 if not provided)
    total_unit_cells: Optional[int] = None  # P*U (defaults to 1 if not provided)
    
    # Mechanical properties (from results.xlsx or ROI selector)
    effective_modulus: Optional[float] = None  # MPa - Median E_init
    effective_modulus_std: Optional[float] = None  # MPa - Std deviation of E_init
    supplementary_info: Dict = field(default_factory=dict)  # Supplementary/secondary information (e.g., individual E_init values)
    
    relative_density: Optional[float] = None  # Auto-calculated: ρ*/ρ_s
    
    # Test information
    test_types: list = field(default_factory=list)
    notes: str = ""
    custom_properties: Dict[str, any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Convert string enums to proper enum types."""
        if isinstance(self.architecture_type, str):
            self.architecture_type = ArchitectureType(self.architecture_type)
        if isinstance(self.fabrication_type, str):
            self.fabrication_type = FabricationType(self.fabrication_type)
    
    def calculate_relative_density(self, material_density_solid: float) -> Optional[float]:
        """Calculate relative density ρ*/ρ_s.
        
        Args:
            material_density_solid: Solid material density in g/cm³
            
        Returns:
            Relative density (dimensionless) or None if insufficient data
        """
        if self.relative_density is not None:
            return self.relative_density
        
        if self.volume is None:
            return None
        
        if self.equivalent_area is None:
            return None
        
        # Convert volume from mm³ to cm³
        volume_cm3 = self.volume / 1000.0
        rel_volume_cm3 = self.equivalent_area / 100.0 * (self.height / 10.0)  # mm² to cm² * mm to cm
        
        # Calculate relative density
        rel_density = volume_cm3 / rel_volume_cm3
        
        return rel_density
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization (streamlined format)."""
        return {
            'sample_id': self.sample_id,
            'material_name': self.material_name,
            'architecture_type': self.architecture_type.value,
            'fabrication_type': self.fabrication_type.value,
            'height': self.height,
            'diameter': self.diameter,
            'equivalent_area': self.equivalent_area,
            'volume': self.volume,
            'mass': self.mass,
            'num_fibers': self.num_fibers,
            'fiber_radius': self.fiber_radius,
            'fiber_gap': self.fiber_gap,
            'braid_angle': self.braid_angle,
            'effective_modulus': self.effective_modulus,
            'effective_modulus_std': self.effective_modulus_std,
            'supplementary_info': self.supplementary_info,
            'relative_density': self.relative_density,
            'test_types': self.test_types,
            'notes': self.notes,
            'custom_properties': self.custom_properties,
            'unit_cells_x': self.unit_cells_x,
            'unit_cells_y': self.unit_cells_y,
            'total_unit_cells': self.total_unit_cells
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'SampleMetadata':
        """Create SampleMetadata from dictionary."""
        # Convert string values back to enums
        if isinstance(data.get('architecture_type'), str):
            data['architecture_type'] = ArchitectureType(data['architecture_type'])
        if isinstance(data.get('fabrication_type'), str):
            data['fabrication_type'] = FabricationType(data['fabrication_type'])
        
        # Remove fields that don't exist in streamlined version (for backwards compatibility)
        deprecated_fields = ['outer_radius', 'inner_radius', 'num_fibers_width', 'num_fibers_length',
                           'effective_modulus_n_samples', 'effective_modulus_method', 
                           'effective_modulus_roi', 'effective_modulus_r_squared', 'supplementary',
                           'stiffness_contrast_ratio', 'safe_operating_range', 'modulus_features',
                           'cooperative_gain_factor', 'energy_and_recovery_features',
                           'ultimate_strength', 'ultimate_strength_std']
        for field in deprecated_fields:
            data.pop(field, None)
        
        # Handle backward compatibility: rename effective_modulus_initial to effective_modulus
        if 'effective_modulus_initial' in data:
            data['effective_modulus'] = data.pop('effective_modulus_initial')
        
        # Separate valid dataclass fields from custom properties
        valid_fields = set(cls.__dataclass_fields__.keys())
        init_data = {}
        custom_props = {}
        
        for key, value in data.items():
            if key in valid_fields:
                init_data[key] = value
            else:
                custom_props[key] = value
        
        # Create instance with valid fields
        instance = cls(**init_data)
        
        # Add custom properties
        instance.custom_properties.update(custom_props)
        
        return instance


@dataclass
class SampleDatabase:
    """Database of sample metadata.
    
    Stores metadata for multiple samples and provides lookup functionality.
    """
    samples: Dict[str, SampleMetadata] = field(default_factory=dict)
    representative_color_mapping: Dict[str, str] = field(default_factory=dict)
    
    def add_sample(self, sample: SampleMetadata):
        """Add a sample to the database."""
        self.samples[sample.sample_id] = sample
    
    def get_sample(self, sample_id: str) -> Optional[SampleMetadata]:
        """Get sample metadata by ID."""
        return self.samples.get(sample_id)
    
    def get_samples_by_type(self, sample_type: str) -> list:
        """Get all samples of a specific type (e.g., all W6 samples).
        
        Args:
            sample_type: Type prefix (e.g., "W6", "L9")
            
        Returns:
            List of SampleMetadata matching the type
        """
        return [
            sample for sample_id, sample in self.samples.items()
            if sample_id.startswith(sample_type)
        ]
    
    def save_to_json(self, filepath: Path):
        """Save sample database to JSON file."""
        data = {
            'samples': {
                sample_id: sample.to_dict()
                for sample_id, sample in self.samples.items()
            },
            'representative_color_mapping': self.representative_color_mapping
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load_from_json(cls, filepath: Path) -> 'SampleDatabase':
        """Load sample database from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        db = cls()
        for sample_id, sample_data in data.get('samples', {}).items():
            db.add_sample(SampleMetadata.from_dict(sample_data))
        
        # Load representative color mapping if present
        db.representative_color_mapping = data.get('representative_color_mapping', {})
        
        return db


def load_sample_database(filepath: Path) -> SampleDatabase:
    """Load sample database from JSON file.
    
    Args:
        filepath: Path to the sample database JSON
        
    Returns:
        SampleDatabase with loaded samples
    """
    if not filepath.exists():
        print(f"Warning: Sample database not found at {filepath}")
        return SampleDatabase()
    
    return SampleDatabase.load_from_json(filepath)


# ============================================================================
# Utility Functions for Sample Metadata Access
# ============================================================================

def GetSampleMetadata(sample_type: str, sample_metadata_path: Path) -> Dict:
    """
    Get metadata for a specific sample type.
    
    Parameters
    ----------
    sample_type : str
        Sample type identifier (e.g., 'W6_100')
    sample_metadata_path : Path
        Path to sample_metadata.json
        
    Returns
    -------
    metadata : dict
        Metadata dictionary for the sample type containing:
        - Geometric properties (height, diameter, area, volume)
        - Material properties
        - Mechanical properties (effective_modulus, etc.)
        - Topological properties (num_fibers, unit_cells, etc.)
        
    Examples
    --------
    >>> metadata_path = Path('configs/case-1/sample_metadata.json')
    >>> metadata = GetSampleMetadata('W6_100', metadata_path)
    >>> print(f"Area: {metadata['equivalent_area']} mm²")
    """
    from metatextile_mechanalyzer.core.json_utils import load_json
    
    # Load sample metadata
    sample_metadata = load_json(sample_metadata_path)
    
    # Check if sample type exists
    if sample_type not in sample_metadata['samples']:
        available_types = list(sample_metadata['samples'].keys())
        raise ValueError(
            f"Sample type '{sample_type}' not found in metadata. "
            f"Available types: {available_types}"
        )
    
    return sample_metadata['samples'][sample_type]


def AddSampleMetadataProperty(
    sample_metadata_path: Path,
    property_name: str,
    property_values: Dict[str, Any],
    property_description: Optional[str] = None,
    overwrite: bool = False
) -> bool:
    """
    Add a new property to all samples in sample_metadata.json.
    
    Parameters
    ----------
    sample_metadata_path : Path
        Path to sample_metadata.json
    property_name : str
        Name of the new property (e.g., 'locking_strain')
    property_values : dict
        Dictionary mapping sample_type to property value
        e.g., {'W6_100': 0.182, 'AW6-2x2_100': 0.215, ...}
    property_description : str, optional
        Description of the property (stored in supplementary_info)
    overwrite : bool
        If True, overwrite existing property. If False, raise error if exists.
        
    Returns
    -------
    success : bool
        True if property was added
        
    Examples
    --------
    >>> locking_strains = {
    ...     'W6_100': 0.182,
    ...     'AW6-2x2_100': 0.215
    ... }
    >>> AddSampleMetadataProperty(
    ...     metadata_path,
    ...     'locking_strain',
    ...     locking_strains,
    ...     'Strain at jamming transition'
    ... )
    """
    from metatextile_mechanalyzer.core.json_utils import load_json, save_json 
    
    # Load current metadata
    sample_metadata = load_json(sample_metadata_path)
    
    # Check if property already exists
    first_sample = list(sample_metadata['samples'].values())[0]
    if property_name in first_sample and not overwrite:
        raise ValueError(
            f"Property '{property_name}' already exists. "
            f"Use overwrite=True to replace it."
        )
    
    # Add property to each sample
    for sample_type, property_value in property_values.items():
        if sample_type in sample_metadata['samples']:
            sample_metadata['samples'][sample_type][property_name] = property_value
            
            # Add description to supplementary_info if provided
            if property_description:
                if 'supplementary_info' not in sample_metadata['samples'][sample_type]:
                    sample_metadata['samples'][sample_type]['supplementary_info'] = {}
                
                sample_metadata['samples'][sample_type]['supplementary_info'][
                    f'{property_name}_description'
                ] = property_description
        else:
            print(f"Warning: Sample type '{sample_type}' not found in metadata")
    
    # Save updated metadata
    save_json(sample_metadata, sample_metadata_path, backup=True)
    
    return True


def SaveNewProperty(
    sample_metadata_path: Path,
    sample_type: str,
    property_name: str,
    property_value: Any,
    update_if_different: bool = True
) -> tuple:
    """
    Save a new extracted property for a specific sample type.
    
    If property exists and is different, update it (if update_if_different=True).
    
    Parameters
    ----------
    sample_metadata_path : Path
        Path to sample_metadata.json
    sample_type : str
        Sample type to update
    property_name : str
        Property name
    property_value : any
        Property value
    update_if_different : bool
        Update if existing value is different
        
    Returns
    -------
    updated : bool
        True if property was updated
    old_value : any or None
        Previous value if it existed and was different
        
    Examples
    --------
    >>> SaveNewProperty(
    ...     metadata_path,
    ...     'W6_100',
    ...     'locking_strain',
    ...     0.182
    ... )
    (True, None)
    """
    from metatextile_mechanalyzer.core.json_utils import load_json, save_json
    
    # Load metadata
    sample_metadata = load_json(sample_metadata_path)
    
    if sample_type not in sample_metadata['samples']:
        raise ValueError(f"Sample type '{sample_type}' not found in metadata")
    
    sample = sample_metadata['samples'][sample_type]
    
    # Check if property exists
    old_value = None
    if property_name in sample:
        old_value = sample[property_name]
        
        # Check if different
        if old_value == property_value:
            # No change needed
            return False, old_value
        
        if not update_if_different:
            # Don't update
            return False, old_value
    
    # Update property
    sample_metadata['samples'][sample_type][property_name] = property_value
    
    # Save
    save_json(sample_metadata, sample_metadata_path, backup=True)
    
    return True, old_value


def GetSampleTypePalette(sample_metadata_path: Path, sample_type: str) -> str:
    """
    Get color palette name for a specific sample type.
    
    Parameters
    ----------
    sample_metadata_path : Path
        Path to sample_metadata.json
    sample_type : str
        Sample type identifier
        
    Returns
    -------
    palette_name : str
        Color palette name (e.g., 'gray', 'blue', 'pink', etc.)
        
    Examples
    --------
    >>> metadata_path = Path('configs/case-1/sample_metadata.json')
    >>> palette_name = GetSampleTypePalette(metadata_path, 'W6_100')
    >>> print(palette_name)
    gray
    """
    from metatextile_mechanalyzer.core.json_utils import load_json
    
    # Load metadata
    sample_metadata = load_json(sample_metadata_path)
    
    # Get color mapping
    color_mapping = sample_metadata.get('representative_color_mapping', {})
    
    if sample_type not in color_mapping:
        print(f"Warning: No color defined for {sample_type}, using default 'gray'")
        return 'gray'
    
    return color_mapping[sample_type]


def GetSampleTypeRepresentativeColor(
    sample_metadata_path: Path,
    sample_type: str
) -> str:
    """
    Get representative color (hex code) for a specific sample type.
    
    Uses the palette database to retrieve the representative tone.
    
    Parameters
    ----------
    sample_metadata_path : Path
        Path to sample_metadata.json
    sample_type : str
        Sample type identifier
        
    Returns
    -------
    color : str
        Hex color code (e.g., '#C0C0C0')
        
    Examples
    --------
    >>> metadata_path = Path('configs/case-1/sample_metadata.json')
    >>> color = GetSampleTypeRepresentativeColor(metadata_path, 'W6_100')
    >>> print(color)
    #C0C0C0
    """
    from metatextile_mechanalyzer.core.palette_database import get_representative_color
    
    palette_name = GetSampleTypePalette(sample_metadata_path, sample_type)
    color = get_representative_color(palette_name)
    
    if color is None:
        print(f"Warning: Palette '{palette_name}' not found in database, using gray")
        return '#C0C0C0'
    
    return color


def GetAllSampleTypePalettes(sample_metadata_path: Path) -> Dict[str, str]:
    """
    Get color palettes for all sample types.
    
    Parameters
    ----------
    sample_metadata_path : Path
        Path to sample_metadata.json
        
    Returns
    -------
    palettes : dict
        Dictionary mapping sample_type to color
        
    Examples
    --------
    >>> palettes = GetAllSampleTypePalettes(metadata_path)
    >>> for sample, color in palettes.items():
    ...     print(f"{sample}: {color}")
    """
    from metatextile_mechanalyzer.core.json_utils import load_json
    
    sample_metadata = load_json(sample_metadata_path)
    return sample_metadata.get('representative_color_mapping', {})


if __name__ == '__main__':
    # Example: Load and use sample database
    config_path = Path('configs/case-1/sample_metadata.json')
    db = load_sample_database(config_path)
    sample = db.get_sample("W6-#1")
    if sample:
        print(f"\nSample W6-#1:")
        print(f"  Material: {sample.material_name}")
        print(f"  Architecture: {sample.architecture_type.value}")
        print(f"  Fabrication: {sample.fabrication_type.value}")
        print(f"  Height: {sample.height} mm")
        print(f"  Mass: {sample.mass} g")
        print(f"  Equivalent Area: {sample.equivalent_area:.2f} mm²" if sample.equivalent_area else "  Equivalent Area: N/A")
        print(f"  Volume: {sample.volume:.2f} mm³" if sample.volume else "  Volume: N/A")
        print(f"  Relative Density: {sample.relative_density:.4f}" if sample.relative_density else "  Relative Density: N/A")