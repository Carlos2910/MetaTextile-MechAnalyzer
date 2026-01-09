#!/usr/bin/env python3
"""
Configuration system for flexible plotting of textile test data.

This module defines color palettes, type groupings, and plotting configurations
that can be easily modified without changing the main plotting logic.

# Color Palette System

## Default Palettes
This module provides 8 predefined color palettes that are always available:
- gray: Grayscale with orchid accent
- blue: Navy to light blue
- pink: Magenta/pink tones
- green: Dark to light green
- orange: Dark to light orange
- purple: Dark to light purple
- red: Dark to light red
- teal: Teal/cyan tones

Each palette has:
- **tones**: Multiple shades from dark to light for plotting multiple samples
- **antagonist**: Contrasting color for highlights
- **supplementary**: Additional accent color
- **representative_tone**: Specific hex color to use as the single representative color
  (used for statistics plots, legends, and any situation requiring one color per type)

## Using Palettes in Config JSON
You can reference default palettes by name in your config JSON:
```json
{
  "type_groups": [
    {
      "types": ["W6", "L6"],
      "palette_name": "gray"  // References default gray palette
    }
  ],
  "representative_color_mapping": {
    "W6": "gray",  // W6 uses gray palette's representative color
    "L6": "teal"   // L6 uses teal palette's representative color
  }
}
```

## Adding Custom Palettes
You can add custom palettes in your config JSON:
```json
{
  "palettes": {
    "my_custom": {
      "name": "my_custom",
      "tones": ["#1a1a1a", "#4d4d4d", "#808080"],
      "antagonist": "#ff0000",
      "supplementary": "#00ff00",
      "representative_tone": "#4d4d4d",
      "description": "My custom palette"
    }
  },
  "type_groups": [
    {
      "types": ["MyType"],
      "palette_name": "my_custom"  // References your custom palette
    }
  ]
}
```

Custom palettes are merged with defaults when loading the config.
Custom palettes with the same name as defaults will override the default.

## Listing Available Palettes
Run: python -m metatextile_mechanalyzer.plotting.plot_config --list-palettes
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import json
from pathlib import Path

from metatextile_mechanalyzer.core.palette_database import ColorPalette, PALETTE_DATABASE


@dataclass
class TypeGroup:
    """Defines a group of sample types that share a color palette.
    
    Attributes:
        types: List of type names (matches 'Type' column in results.xlsx)
        palette_name: Name of the ColorPalette to use
        material: Material type (e.g., 'Nitinol', 'Steel', etc.)
        description: Optional description
    """
    types: List[str]
    palette_name: str
    material: str = "Nitinol"
    description: str = ""


@dataclass
class PlotConfig:
    """Main configuration for plotting behavior.
    
    Attributes:
        palettes: Dictionary of available color palettes
        type_groups: List of TypeGroup assignments for curve plots
        representative_color_mapping: Type to palette mapping for representative colors
                                     (used when a single color per type is needed, e.g., stats plots)
        column_mappings: Column name mappings for different data types
        test_types: List of test types to process
        plot_types: Dictionary of plot types to generate
        font_config: Font configuration settings
        data_folder: Path to the root data folder (relative or absolute)
    """
    palettes: Dict[str, ColorPalette] = field(default_factory=dict)
    type_groups: List[TypeGroup] = field(default_factory=list)
    representative_color_mapping: Dict[str, str] = field(default_factory=dict)
    column_mappings: Dict[str, str] = field(default_factory=dict)
    test_types: List[str] = field(default_factory=list)
    plot_types: Dict[str, bool] = field(default_factory=dict)
    font_config: Dict[str, any] = field(default_factory=dict)
    data_folder: str = ""
    
    def get_palette(self, palette_name: str) -> Optional[ColorPalette]:
        """Get a palette by name."""
        return self.palettes.get(palette_name)
    
    def get_palette_for_type(self, type_name: str, use_representative: bool = False) -> Optional[ColorPalette]:
        """Get the palette assigned to a specific type.
        
        Args:
            type_name: The type name to look up
            use_representative: If True, uses representative_color_mapping; else uses type_groups
        
        Returns:
            ColorPalette or None if not found
        """
        if use_representative:
            palette_name = self.representative_color_mapping.get(type_name)
            return self.get_palette(palette_name) if palette_name else None
        else:
            for group in self.type_groups:
                if type_name in group.types:
                    return self.get_palette(group.palette_name)
            return None
    
    def get_types_sharing_palette(self, palette_name: str) -> List[str]:
        """Get all types that share a specific palette."""
        types = []
        for group in self.type_groups:
            if group.palette_name == palette_name:
                types.extend(group.types)
        return types
    
    def save_to_json(self, filepath: Path, include_default_palettes: bool = False):
        """Save configuration to JSON file.
        
        Args:
            filepath: Path to save the JSON file
            include_default_palettes: If True, includes all palettes (including defaults).
                                     If False, only saves custom palettes not in DEFAULT_PALETTES.
        """
        # Determine which palettes to save
        if include_default_palettes:
            palettes_to_save = self.palettes
        else:
            # Only save custom palettes (not in PALETTES)
            palettes_to_save = {
                name: p for name, p in self.palettes.items()
                if name not in PALETTES
            }
        
        config_dict = {
            'data_folder': self.data_folder,
            'palettes': {
                name: {
                    'name': p.name,
                    'tones': p.tones,
                    'antagonist': p.antagonist,
                    'supplementary': p.supplementary,
                    'description': p.description
                } for name, p in palettes_to_save.items()
            },
            'type_groups': [
                {
                    'types': g.types,
                    'palette_name': g.palette_name,
                    'material': g.material,
                    'description': g.description
                } for g in self.type_groups
            ],
            'representative_color_mapping': self.representative_color_mapping,
            'column_mappings': self.column_mappings,
            'test_types': self.test_types,
            'plot_types': self.plot_types,
            'font_config': self.font_config
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load_from_json(cls, filepath: Path) -> 'PlotConfig':
        """Load configuration from JSON file.
        
        Loads custom palettes from JSON and merges them with PALETTES.
        Custom palettes override defaults if they have the same name.
        """
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        # Start with default palettes
        palettes = PALETTES.copy()
        
        # Merge/override with custom palettes from JSON
        custom_palettes = {
            name: ColorPalette(**palette_data)
            for name, palette_data in config_dict.get('palettes', {}).items()
        }
        palettes.update(custom_palettes)
        
        # Reconstruct type groups (with backward compatibility for material field)
        type_groups = []
        for group_data in config_dict.get('type_groups', []):
            # Handle backward compatibility - if material is not present, use default "Nitinol"
            if 'material' not in group_data:
                group_data['material'] = "Nitinol"
            type_groups.append(TypeGroup(**group_data))
        
        return cls(
            palettes=palettes,
            type_groups=type_groups,
            representative_color_mapping=config_dict.get('representative_color_mapping', {}),
            column_mappings=config_dict.get('column_mappings', {}),
            test_types=config_dict.get('test_types', []),
            plot_types=config_dict.get('plot_types', {}),
            font_config=config_dict.get('font_config', {}),
            data_folder=config_dict.get('data_folder', '')
        )


# ============================================================================
# Import Palette Database
# ============================================================================
# Use the centralized palette database from core module
PALETTES = PALETTE_DATABASE


def create_template_config() -> PlotConfig:
    """Create a minimal template configuration for users to fill in.
    
    This is used by --save-default-config to create a clean template
    with empty type groups and palette mappings.
    """
    config = PlotConfig(
        palettes=PALETTES.copy(),
        column_mappings={
            'strain': '(mm/mm)',
            'load': '(N normalized)',
            'load_log': '(N normalized log)',
            'displacement': '(mm)'
        },
        test_types=['Breakage', 'Cycle', 'MultiCycles'],
        plot_types={
            'breakage_shared_linear': True,
            'breakage_shared_log': True,
            'breakage_individual': True,
            'cycle_per_type': True,
            'multicycle_individual': True
        },
        font_config={
            'family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 10
        }
    )
    
    # Set placeholder data folder
    config.data_folder = "YourDataFolder"
    
    # Create empty type groups as template
    config.type_groups = [
        TypeGroup(
            types=[],
            palette_name='',
            material='Nitinol',
            description=''
        ),
        TypeGroup(
            types=[],
            palette_name='',
            material='Nitinol',
            description=''
        ),
    ]
    
    # Create empty representative color mapping as template
    config.representative_color_mapping = {
        '': '',
        '': '',
    }
    
    return config


def print_available_palettes():
    """Print all available default palettes in a formatted way."""
    print("\nAvailable Default Palettes:")
    print("=" * 60)
    for name, palette in PALETTES.items():
        print(f"\n{name}:")
        print(f"  Description: {palette.description}")
        print(f"  Tones: {len(palette.tones)} colors from {palette.tones[0]} to {palette.tones[-1]}")
        print(f"  Antagonist: {palette.antagonist}")
        print(f"  Supplementary: {palette.supplementary}")
    print("=" * 60)
    print("\nUsage in config JSON:")
    print('  "palette_name": "blue"  // Just reference by name!')
    print("\nTo add custom palettes, define them in the 'palettes' section of your JSON.")
    print("=" * 60)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Color palette configuration utilities')
    parser.add_argument('--list-palettes', action='store_true', 
                       help='List all available default color palettes')
    
    args = parser.parse_args()
    
    if args.list_palettes:
        print_available_palettes()
    else:
        print("Use --list-palettes to see available palettes")
