# Color Palette Database Documentation

## Overview

The color palette system has been centralized into a single database file that can be accessed by any module in the project. This eliminates code duplication and ensures consistency across all plotting and analysis modules.

## File Structure

### Core Module
- **`core/palette_database.py`**: Centralized palette database with 8 predefined color palettes

### Usage in Other Modules
- **`plotting_analysis/plot_config.py`**: Imports and uses `PALETTE_DATABASE` from core
- **`analysis/utils/config_utils.py`**: Imports helper functions to get colors from palettes

## Available Palettes

The database includes 8 predefined palettes:

| Palette | Representative Color | Tones | Description |
|---------|---------------------|-------|-------------|
| **gray** | `#C0C0C0` | 5 | Grayscale with orchid accent |
| **blue** | `#66BBC9` | 6 | Navy to light blue |
| **pink** | `#EAB5B9` | 6 | Magenta/pink tones |
| **green** | `#A8D5BA` | 7 | Dark to light green |
| **orange** | `#F5C59A` | 7 | Dark to light orange |
| **purple** | `#C9B3D4` | 7 | Dark to light purple |
| **red** | `#E89B9B` | 7 | Dark to light red |
| **teal** | `#7FBFB8` | 6 | Teal/cyan tones |

Each palette includes:
- **tones**: Multiple shades from dark to light
- **antagonist**: Contrasting color for highlights
- **supplementary**: Additional accent color
- **representative_tone**: Single color for statistics plots

## Usage Examples

### Listing All Palettes

```bash
python core/palette_database.py --list
```

### Getting Palette Details

```bash
python core/palette_database.py --palette blue
```

### In Python Code

#### Import the Database

```python
from core.palette_database import (
    get_palette,
    get_representative_color,
    list_available_palettes,
    PALETTE_DATABASE
)
```

#### Get a Palette Object

```python
palette = get_palette('blue')
if palette:
    print(f"Representative color: {palette.get_representative_color()}")
    print(f"All tones: {palette.tones}")
    print(f"Darkest: {palette.get_darkest()}")
    print(f"Lightest: {palette.get_lightest()}")
```

#### Get Just the Representative Color

```python
color = get_representative_color('blue')
# Returns: '#66BBC9'
```

#### List Available Palettes

```python
palettes = list_available_palettes()
# Returns: ['gray', 'blue', 'pink', 'green', 'orange', 'purple', 'red', 'teal']
```

### In Analysis Code

The `config_utils.py` module provides convenient functions:

```python
from analysis.utils.config_utils import (
    GetSampleTypePalette,
    GetSampleTypeRepresentativeColor
)

# Get palette name for a sample type
palette_name = GetSampleTypePalette(metadata_path, 'W6_100')
# Returns: 'gray'

# Get actual hex color for a sample type
color = GetSampleTypeRepresentativeColor(metadata_path, 'W6_100')
# Returns: '#C0C0C0'
```

## ColorPalette Class

The `ColorPalette` dataclass provides methods to access colors:

```python
@dataclass
class ColorPalette:
    name: str
    tones: List[str]
    antagonist: str
    supplementary: str
    representative_tone: str
    description: str
    
    def get_tone(self, index: int) -> str
    def get_darkest(self) -> str
    def get_lightest(self) -> str
    def get_medium(self) -> str
    def get_representative_color(self) -> str
```

## Integration with sample_metadata.json

The `representative_color_mapping` in `sample_metadata.json` stores palette names (not hex colors):

```json
{
  "representative_color_mapping": {
    "W6_100": "gray",
    "AW6-2x2_100": "blue",
    "AW6-3x3_100": "pink",
    "AW6-4x4_100": "green",
    "AL6-4x4": "orange"
  }
}
```

The actual hex colors are resolved at runtime by looking up the palette in the database.

## Benefits

1. **Single Source of Truth**: All palette definitions in one place
2. **No Duplication**: Eliminates duplicate palette code across modules
3. **Easy Maintenance**: Update colors once, affects all modules
4. **Consistency**: Ensures all plots use the same color definitions
5. **Extensibility**: Easy to add new palettes to the database
6. **Type Safety**: Uses dataclasses for better IDE support

## Migration Notes

### Before
```python
# Old way - hardcoded colors
color_mapping = sample_metadata.get('representative_color_mapping', {})
color = color_mapping.get(sample_type, 'gray')  # Returns palette name or color
```

### After
```python
# New way - palette database lookup
from core.palette_database import get_representative_color
palette_name = GetSampleTypePalette(metadata_path, sample_type)
color = get_representative_color(palette_name)  # Returns hex color
```

## Testing

All modules have been updated and tested:
- ✓ `core/palette_database.py` - standalone tests pass
- ✓ `plotting_analysis/plot_config.py` - imports PALETTE_DATABASE
- ✓ `analysis/utils/config_utils.py` - uses palette database functions
- ✓ `pipeline/run_analysis.py` - runs successfully with new structure
