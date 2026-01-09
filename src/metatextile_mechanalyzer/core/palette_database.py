#!/usr/bin/env python3
"""
Centralized color palette database for the textile analysis project.

This module provides predefined color palettes that can be used across all
analysis and plotting modules. Each palette includes multiple tones for gradients,
complementary colors, and a representative tone for single-color visualizations.

Available palettes:
- gray: Grayscale with orchid accent
- blue: Navy to light blue
- pink: Magenta/pink tones
- green: Dark to light green
- orange: Dark to light orange
- purple: Dark to light purple
- red: Dark to light red
- teal: Teal/cyan tones
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ColorPalette:
    """Defines a color palette with multiple tones and complementary colors.
    
    Attributes:
        name: Unique identifier for the palette
        tones: List of colors from darkest to lightest (at least 3 recommended)
        antagonist: Complementary/contrasting color for highlighting
        supplementary: Additional accent color
        representative_tone: Specific color to use as the representative color
        description: Optional description of the palette
    """
    name: str
    tones: List[str]  # List of colors (matplotlib color names or hex)
    antagonist: str   # Contrasting color
    supplementary: str  # Additional accent color
    representative_tone: str = ""  # Specific color to use as representative
    description: str = ""
    
    def get_tone(self, index: int) -> str:
        """Get a specific tone by index (wraps around if index > len(tones))."""
        return self.tones[index % len(self.tones)]
    
    def get_darkest(self) -> str:
        """Get the darkest (first) tone."""
        return self.tones[0]
    
    def get_lightest(self) -> str:
        """Get the lightest (last) tone."""
        return self.tones[-1]
    
    def get_medium(self) -> str:
        """Get the medium tone (middle of the list)."""
        mid_idx = len(self.tones) // 2
        return self.tones[mid_idx]
    
    def get_representative_color(self) -> str:
        """Get the representative color for this palette.
        
        Returns the representative_tone if specified, otherwise the second tone (index 1).
        This color is used when a single representative color is needed
        (e.g., statistics plots, legends, summary visualizations).
        """
        if self.representative_tone:
            return self.representative_tone
        return self.get_tone(1)


# ============================================================================
# Predefined Color Palettes Database
# ============================================================================

PALETTE_DATABASE = {
    'gray': ColorPalette(
        name='gray',
        tones=['#2b2b2b', '#5a5a5a', '#8c8c8c', '#b8b8b8', '#d9d9d9'],
        antagonist="orchid",
        supplementary='#FFB570',  # orange
        representative_tone='#C0C0C0',  # Soft green-gray
        description='Grayscale palette with orchid accent'
    ),
    'sandstone': ColorPalette(
        name='sandstone',
        tones=['#4b3d33', '#78665a', '#a39081', '#c6b7ab', '#e3d9d1', '#f5f0ed'],
        antagonist='#1A5276',  # Deep Ocean Blue (Contrast to the warm earth)
        supplementary='#A0522D',  # Burnt Sienna (Enhances the desert feel)
        representative_tone='#C9B9AD',  # Soft Warm Taupe
        description='Warm desert and sandstone palette with deep navy highlights'
    ),
    'slate_carbon': ColorPalette(
        name='slate_carbon',
        tones=['#121212', '#1E2124', '#36393E', '#424549', '#72767D'],
        antagonist="#00FFFF",
        supplementary='#FF7070',  # Soft Coral/Red
        representative_tone='#2F3136',  # Soft Dark Charcoal
        description='Deep slate and carbon palette with cyan highlights'
    ),
    'brown': ColorPalette(
        name='brown',
        tones=['#261c15', '#3d2b1f', '#5c4033', '#8b5e3c', '#bc8f8f'],
        antagonist='#00FFC2',  # Mint Teal
        supplementary='#FFD700',  # Gold
        representative_tone="#74635D",  # Soft Dark Mocha
        description='Rich earthy brown palette with a mint-teal accent'
    ),
    'blue': ColorPalette(
        name='blue',
        tones=['#08306b', '#2171b5', '#4292c6', '#6baed6', '#9ecae1', '#c6dbef'],
        antagonist='#d62728',  # red
        supplementary='#ff7f0e',  # orange
        representative_tone='#66BBC9',  # Medium blue-cyan
        description='Blue palette from dark navy to light blue'
    ),
    'pink': ColorPalette(
        name='pink',
        tones=['#7a0177', '#ae017e', '#dd3497', '#f768a1', '#fa9fb5', '#fcc5c0'],
        antagonist='#2ca02c',  # green
        supplementary='#ff7f0e',  # orange
        representative_tone='#EAB5B9',  # Soft pink
        description='Pink/magenta palette'
    ),
    'green': ColorPalette(
        name='green',
        tones=['#00441b', '#006d2c', '#238b45', '#41ab5d', '#74c476', '#a1d99b', '#c7e9c0'],
        antagonist='#d62728',  # red
        supplementary='#9467bd',  # purple
        representative_tone='#A8D5BA',  # Soft mint green
        description='Green palette from dark to light'
    ),
    'sage': ColorPalette(
        name='sage',
        tones=['#313d33', '#4d5d50', '#748777', '#9aaf9d', '#c1d1c4', '#e2e9e3'],
        antagonist='#7d4e5b',  # Muted Dusty Rose
        supplementary='#f4e1d2',  # Soft Apricot/Cream
        representative_tone='#A9BBA9',  # Soft Dusty Sage
        description='Muted, earthy green-grey palette for a calm and organic feel'
    ),
    'orange': ColorPalette(
        name='orange',
        tones=['#7f2704', '#a63603', '#d94801', '#f16913', '#fd8d3c', '#fdae6b', '#fdd0a2'],
        antagonist='#1f77b4',  # blue
        supplementary='#2ca02c',  # green
        representative_tone='#F5C59A',  # Soft peach-orange
        description='Orange palette from dark to light'
    ),
    'purple': ColorPalette(
        name='purple',
        tones=['#3f007d', '#54278f', '#6a51a3', '#807dba', '#9e9ac8', '#bcbddc', '#dadaeb'],
        antagonist='#ff7f0e',  # orange
        supplementary='#2ca02c',  # green
        representative_tone='#C9B3D4',  # Soft lavender
        description='Purple palette from dark to light'
    ),
    'red': ColorPalette(
        name='red',
        tones=['#67000d', '#a50f15', '#cb181d', '#ef3b2c', '#fb6a4a', '#fc9272', '#fcbba1'],
        antagonist='#2ca02c',  # green
        supplementary='#1f77b4',  # blue
        representative_tone='#E89B9B',  # Soft coral-red
        description='Red palette from dark to light'
    ),
    'teal': ColorPalette(
        name='teal',
        tones=['#00441b', '#006d5b', '#00a884', '#26c0a8', '#66d5c5', '#a8e6cf'],
        antagonist='#e74c3c',  # red
        supplementary='#9b59b6',  # purple
        representative_tone='#7FBFB8',  # Soft teal
        description='Teal/cyan palette'
    ),
    'yellow': ColorPalette(
        name='yellow',
        tones=['#FFFFE0', '#FFFACD', '#FAFAD2', '#F0E68C', '#EEE8AA', '#F5DEB3'],
        antagonist='#2ca02c',  # green
        supplementary='#1f77b4',  # blue
        representative_tone='#F5E5A0',  # Soft yellow
        description='Yellow palette from light to dark'
    ),
    'traffic_light': ColorPalette(
        name='traffic_light',
        tones=[
            '#A8D5BA',  # Pastel green (safe zone)
            '#B8DDB8',  # Light pastel green
            '#C8E5B8',  # Very light pastel green
            '#D8EDB8',  # Pale green-yellow
            '#E8E8A8',  # Pale yellow-green
            '#F5E5A0',  # Pastel yellow
            '#F5D89F',  # Light pastel yellow
            '#F5CB9E',  # Peachy yellow
            '#F5BE9D',  # Light pastel orange
            '#F5B19C',  # Pastel orange-red
            '#F0A49A',  # Light pastel coral
            '#EB9898',  # Pastel coral-red
            '#E89B9B'   # Soft pastel red (warning zone)
        ],
        antagonist='#4A4A4A',  # dark gray
        supplementary='#FFFFFF',  # white
        representative_tone='#F5E5A0',  # Pastel yellow (middle/caution)
        description='Traffic light palette with pastel tones - green (safe) to yellow (caution) to red (warning)'
    ),
}


def get_palette(palette_name: str) -> Optional[ColorPalette]:
    """Get a palette by name from the database.
    
    Args:
        palette_name: Name of the palette to retrieve
        
    Returns:
        ColorPalette object if found, None otherwise
    """
    return PALETTE_DATABASE.get(palette_name)


def get_representative_color(palette_name: str) -> Optional[str]:
    """Get the representative color for a palette.
    
    Args:
        palette_name: Name of the palette
        
    Returns:
        Hex color string if found, None otherwise
    """
    palette = get_palette(palette_name)
    return palette.get_representative_color() if palette else None


def list_available_palettes() -> List[str]:
    """Get a list of all available palette names.
    
    Returns:
        List of palette names
    """
    return list(PALETTE_DATABASE.keys())


def print_palette_info():
    """Print information about all available palettes."""
    print("\nAvailable Color Palettes:")
    print("=" * 60)
    for name, palette in PALETTE_DATABASE.items():
        print(f"\n{name}:")
        print(f"  Description: {palette.description}")
        print(f"  Tones: {len(palette.tones)} colors")
        print(f"  Representative: {palette.get_representative_color()}")
        print(f"  Antagonist: {palette.antagonist}")
        print(f"  Supplementary: {palette.supplementary}")
    print("=" * 60)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Color palette database utilities')
    parser.add_argument('--list', action='store_true', 
                       help='List all available color palettes')
    parser.add_argument('--palette', type=str,
                       help='Show details for a specific palette')
    
    args = parser.parse_args()
    
    if args.list:
        print_palette_info()
    elif args.palette:
        palette = get_palette(args.palette)
        if palette:
            print(f"\nPalette: {palette.name}")
            print(f"Description: {palette.description}")
            print(f"Tones: {palette.tones}")
            print(f"Representative: {palette.get_representative_color()}")
            print(f"Antagonist: {palette.antagonist}")
            print(f"Supplementary: {palette.supplementary}")
        else:
            print(f"Palette '{args.palette}' not found.")
            print(f"Available: {', '.join(list_available_palettes())}")
    else:
        print("Use --list to see all palettes or --palette <name> for details")
