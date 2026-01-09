#!/usr/bin/env python3
"""
Material properties configuration system.

This module defines material properties (e.g., Nitinol, Ti-6Al-4V, etc.)
that are used in mechanical characterization calculations.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional
import json
from pathlib import Path


@dataclass
class MaterialProperties:
    """Material properties for analysis calculations.
    
    Attributes:
        name: Material name (e.g., "Nitinol", "Ti-6Al-4V")
        density_solid: Solid material density (ρ_s) in g/cm³
        elastic_modulus_solid: Solid material elastic modulus (E_solid) in GPa
        yield_strength: Yield strength in MPa (optional)
        ultimate_strength: Ultimate tensile strength in MPa (optional)
        poisson_ratio: Poisson's ratio (dimensionless)
        thermal_expansion: Coefficient of thermal expansion in 1/K (optional)
        description: Material description
        custom_properties: Dictionary for additional material-specific properties
    """
    name: str
    density_solid: float  # g/cm³
    elastic_modulus_solid: float  # GPa
    yield_strength: Optional[float] = None  # MPa
    ultimate_strength: Optional[float] = None  # MPa
    poisson_ratio: Optional[float] = None
    thermal_expansion: Optional[float] = None  # 1/K
    description: str = ""
    custom_properties: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'name': self.name,
            'density_solid': self.density_solid,
            'elastic_modulus_solid': self.elastic_modulus_solid,
            'yield_strength': self.yield_strength,
            'ultimate_strength': self.ultimate_strength,
            'poisson_ratio': self.poisson_ratio,
            'thermal_expansion': self.thermal_expansion,
            'description': self.description,
            'custom_properties': self.custom_properties
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'MaterialProperties':
        """Create MaterialProperties from dictionary."""
        return cls(**data)


@dataclass
class MaterialDatabase:
    """Database of material properties.
    
    Stores multiple materials and provides lookup functionality.
    """
    materials: Dict[str, MaterialProperties] = field(default_factory=dict)
    
    def add_material(self, material: MaterialProperties):
        """Add a material to the database."""
        self.materials[material.name] = material
    
    def get_material(self, name: str) -> Optional[MaterialProperties]:
        """Get material properties by name."""
        return self.materials.get(name)
    
    def save_to_json(self, filepath: Path):
        """Save material database to JSON file."""
        data = {
            'materials': {
                name: mat.to_dict() 
                for name, mat in self.materials.items()
            }
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load_from_json(cls, filepath: Path) -> 'MaterialDatabase':
        """Load material database from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        db = cls()
        for name, mat_data in data.get('materials', {}).items():
            db.add_material(MaterialProperties.from_dict(mat_data))
        return db


# Default material properties database
DEFAULT_MATERIALS = MaterialDatabase()

# Nitinol (Shape Memory Alloy)
DEFAULT_MATERIALS.add_material(MaterialProperties(
    name="Nitinol",
    density_solid=6.45,  # g/cm³
    elastic_modulus_solid=83.0,  # GPa (austenite phase)
    yield_strength=195.0,  # MPa (superelastic plateau start)
    ultimate_strength=1900.0,  # MPa
    poisson_ratio=0.33,
    thermal_expansion=11.0e-6,  # 1/K
    description="Nickel-Titanium shape memory alloy (austenite phase)",
    custom_properties={
        'martensite_modulus': 28.0,  # GPa (martensite phase)
        'transformation_stress': 400.0,  # MPa
        'austenite_finish_temp': 273.15 + 10,  # K (Af temperature)
    }
))

# Titanium Ti-6Al-4V
DEFAULT_MATERIALS.add_material(MaterialProperties(
    name="Ti-6Al-4V",
    density_solid=4.43,  # g/cm³
    elastic_modulus_solid=113.8,  # GPa
    yield_strength=880.0,  # MPa
    ultimate_strength=950.0,  # MPa
    poisson_ratio=0.342,
    thermal_expansion=8.6e-6,  # 1/K
    description="Titanium alloy Grade 5"
))

# Stainless Steel 316L
DEFAULT_MATERIALS.add_material(MaterialProperties(
    name="SS316L",
    density_solid=8.0,  # g/cm³
    elastic_modulus_solid=193.0,  # GPa
    yield_strength=170.0,  # MPa (annealed)
    ultimate_strength=485.0,  # MPa
    poisson_ratio=0.27,
    thermal_expansion=15.9e-6,  # 1/K
    description="Stainless Steel 316L (annealed)"
))


def create_default_material_config(output_path: Path):
    """Create a default material configuration file.
    
    Args:
        output_path: Path to save the configuration JSON
    """
    DEFAULT_MATERIALS.save_to_json(output_path)
    print(f"Default material configuration saved to: {output_path}")


def load_material_config(filepath: Path) -> MaterialDatabase:
    """Load material configuration from JSON file.
    
    Args:
        filepath: Path to the material configuration JSON
        
    Returns:
        MaterialDatabase with loaded materials
    """
    if not filepath.exists():
        print(f"Warning: Material config not found at {filepath}, using defaults")
        return DEFAULT_MATERIALS
    
    return MaterialDatabase.load_from_json(filepath)


if __name__ == '__main__':
    # Example: Create default configuration
    config_path = Path('material_properties.json')
    create_default_material_config(config_path)
    
    # Example: Load and use
    db = load_material_config(config_path)
    nitinol = db.get_material("Nitinol")
    if nitinol:
        print(f"\nNitinol Properties:")
        print(f"  Density: {nitinol.density_solid} g/cm³")
        print(f"  Elastic Modulus: {nitinol.elastic_modulus_solid} GPa")
        print(f"  Description: {nitinol.description}")
