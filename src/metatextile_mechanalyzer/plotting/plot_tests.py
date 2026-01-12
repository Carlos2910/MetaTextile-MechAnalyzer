#!/usr/bin/env python3
"""
Generalized plotting system for textile test data.

Usage:
    python plot_test_and_stats_v2.py --base-dir "/path/to/folder" [--config config.json]

Processes Breakage, Cycle, and MultiCycles test data with configurable color palettes.
"""

import argparse
import re
import sys
import json
import shutil
import csv
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import warnings
from typing import List, Dict, Tuple, Optional

from metatextile_mechanalyzer.plotting.plot_config import PlotConfig, ColorPalette
from metatextile_mechanalyzer.pretreatment.utils import GetMultiCycleSections


REPO_ROOT = Path(__file__).resolve().parents[3]

# Active config directory (set by main()). Used for optional lookups such as
# sample metadata when cleaning Impact data.
ACTIVE_CONFIG_DIR: Optional[Path] = None
_SAMPLE_METADATA_CACHE: Optional[Dict] = None

# Global buffer for extracted heights
heights_buffer = {}

# Impact cleaning: end-of-contact truncation multiplier.
# If post-impact bouncing displacement exceeds X * displacement_at_max_force, truncate.
IMPACT_DISPLACEMENT_CUTOFF_MULTIPLIER = 1.5

# Impact plotting: optionally fade the post-peak (after max force) segment.
IMPACT_FADE_AFTER_MAX_FORCE = False
IMPACT_POST_MAX_ALPHA = 0.5


def parse_args():
    p = argparse.ArgumentParser(description='Plot textile test data with configurable palettes')
    p.add_argument("--config", default=None, help="Path to JSON configuration file (looks in configs/ by default)")
    p.add_argument("--save-default-config", nargs='?', const='default', default=None,
                   help="Save default config to configs/<name>/ and exit (default name: 'default')")
    p.add_argument("--list-palettes", action='store_true',
                   help="List all available default color palettes and exit")
    return p.parse_args()


def configure_plot_fonts(config: PlotConfig):
    """Configure matplotlib/seaborn font settings from config."""
    font_cfg = config.font_config
    params = {}
    
    if 'family' in font_cfg:
        params['font.family'] = font_cfg['family']
    if 'title_size' in font_cfg:
        params['axes.titlesize'] = font_cfg['title_size']
    if 'label_size' in font_cfg:
        params['axes.labelsize'] = font_cfg['label_size']
    if 'tick_size' in font_cfg:
        params['xtick.labelsize'] = font_cfg['tick_size']
        params['ytick.labelsize'] = font_cfg['tick_size']
    if 'legend_size' in font_cfg:
        params['legend.fontsize'] = font_cfg['legend_size']
    
    if params:
        plt.rcParams.update(params)


def parse_filename(fname: str) -> Optional[Dict[str, str]]:
    """Parse filename to extract type and label information.
    
    Expected format: Type-#label_XXX.csv or Type-#label-XXX.csv
    - Type: Everything before -#
    - Label: Number between # and next _ or -
    
    Examples:
        W6-#1_test.csv -> type='W6', label='1'
        AS6-2x2_100-#3_test.csv -> type='AS6-2x2_100', label='3'
        AS6-4x4_0-#2_breakage.csv -> type='AS6-4x4_0', label='2'
        W6SS316L_100-#1-125-R190-316L-ensayo5-results.csv -> type='W6SS316L_100', label='1'
    
    Returns:
        Dictionary with 'type', 'label', 'full_name' or None if no match
    """
    # Support optional Impact energy token right before sample number:
    #   <Type>-<E>J-#<N>...
    # Examples:
    #   AW6-4x4_100-8J-#1-...csv  -> type='AW6-4x4_100', energy_j='8', label='1'
    #   W6_100-#1_test.csv        -> type='W6_100', label='1'
    # Pattern: anything before -# is type, but allow an optional '-<E>J' segment
    m = re.match(r'^(.+?)(?:-(\d+(?:\.\d+)?)J)?-#(\d+)[_-].*\.csv$', fname)
    if not m:
        # Try alternative pattern: ...-#<N>.csv (no separator after label)
        m = re.match(r'^(.+?)(?:-(\d+(?:\.\d+)?)J)?-#(\d+)\.csv$', fname)
    
    if not m:
        return None
    
    type_name, energy_j, label = m.groups()
    return {
        'type': type_name.strip(),
        'label': label.strip(),
        'energy_j': energy_j.strip() if energy_j else None,
        'full_name': fname.replace('.csv', '')
    }


def find_csv_files(directory: Path) -> List[Path]:
    """Find all CSV files in a directory."""
    if not directory.exists():
        return []
    return sorted([p for p in directory.glob('*.csv') if p.is_file()])


def group_files_by_type(files: List[Path]) -> Dict[str, List[Tuple[Path, Dict]]]:
    """Group files by their type.
    
    Returns:
        Dictionary mapping type -> list of (filepath, parsed_info) tuples
    """
    groups = {}
    for f in files:
        info = parse_filename(f.name)
        if info is None:
            warnings.warn(f"Skipping file with unexpected name format: {f.name}")
            continue
        
        type_name = info['type']
        groups.setdefault(type_name, []).append((f, info))
    
    return groups


def filter_files_by_configured_types(files_by_type: Dict[str, List[Tuple[Path, Dict]]],
                                      config: PlotConfig) -> Dict[str, List[Tuple[Path, Dict]]]:
    """Filter files to only include types specified in config.
    
    Args:
        files_by_type: Dictionary mapping type -> list of (filepath, info)
        config: Plot configuration
    
    Returns:
        Filtered dictionary with only configured types
    """
    configured_types = set()
    for group in config.type_groups:
        configured_types.update(group.types)
    
    if not configured_types:
        # If no types configured, return all
        return files_by_type
    
    filtered = {}
    for type_name, file_list in files_by_type.items():
        if type_name in configured_types:
            filtered[type_name] = file_list
    
    return filtered


def read_test_data(filepath: Path, config: PlotConfig) -> Optional[pd.DataFrame]:
    """Read CSV test data file.
    
    For breakage tests, applies strain correction if the extensometer data becomes unreliable.
    If corrections are made, saves the corrected data and backs up the original.
    
    Returns:
        DataFrame with test data or None if error
    """
    try:
        # Impact tests need special handling (units row + pre-contact empty columns)
        if 'Impact' in str(filepath):
            is_raw_export = _is_raw_impact_export(filepath)
            df, mutated = _read_and_clean_impact_csv(filepath)

            if mutated:
                if is_raw_export:
                    # Create Impact-raw folder if it doesn't exist
                    impact_raw_dir = filepath.parent.parent / 'Impact-raw'
                    impact_raw_dir.mkdir(exist_ok=True)

                    # Copy original raw file to Impact-raw
                    shutil.copy2(filepath, impact_raw_dir / filepath.name)

                # Save treated data back to Impact folder
                df.to_csv(filepath, index=False)
                print(f"Cleaned Impact data saved for {filepath.name}")

            return df

        df = pd.read_csv(filepath)

        # Check if this is a breakage test
        if 'Breakage' in str(filepath):
            df, corrections_made = _correct_breakage_strain(df, config, filepath)

            if corrections_made:
                # Create Breakage-raw folder if it doesn't exist
                breakage_raw_dir = filepath.parent.parent / 'Breakage-raw'
                breakage_raw_dir.mkdir(exist_ok=True)

                # Copy original file to Breakage-raw
                shutil.copy2(filepath, breakage_raw_dir / filepath.name)

                # Save corrected data to the original location (Breakage folder)
                df.to_csv(filepath, index=False)
                print(f"Corrected strain data saved for {filepath.name}")

        return df
    except Exception as e:
        warnings.warn(f"Could not read {filepath}: {e}")
        return None


def _load_sample_metadata() -> Optional[Dict]:
    global _SAMPLE_METADATA_CACHE
    if _SAMPLE_METADATA_CACHE is not None:
        return _SAMPLE_METADATA_CACHE
    if ACTIVE_CONFIG_DIR is None:
        return None


def _is_raw_impact_export(filepath: Path) -> bool:
    """Return True if this Impact CSV appears to be a raw export (has a units row)."""
    try:
        with open(filepath, 'r', newline='') as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            units = next(reader, None)
        return bool(units) and str(units[0]).strip().lower() == 'rows'
    except Exception:
        return False


def _truncate_impact_end_of_contact(
    df: pd.DataFrame,
    force_col: str,
    disp_col: str,
    *,
    displacement_multiplier: float,
) -> Tuple[pd.DataFrame, bool]:
    """Apply the dual-trigger truncation described for Impact tests.

    Logic:
    - Find displacement at max force (d_max).
    - Find the first post-peak local minimum in force (start of bounce regime).
    - If displacement after that minimum ever exceeds d_max, then truncate at the
      first index where displacement exceeds X * d_max.
    """
    if df.empty or force_col not in df.columns or disp_col not in df.columns:
        return df, False

    force = pd.to_numeric(df[force_col], errors='coerce').to_numpy()
    disp = pd.to_numeric(df[disp_col], errors='coerce').to_numpy()

    if len(force) < 5 or np.all(np.isnan(force)) or np.all(np.isnan(disp)):
        return df, False

    # Max force index
    try:
        t_max = int(np.nanargmax(force))
    except Exception:
        return df, False

    if t_max < 0 or t_max >= len(disp):
        return df, False

    d_max = disp[t_max]
    if not np.isfinite(d_max) or d_max <= 0:
        return df, False

    # First post-peak local minimum in force
    t_min = None
    for i in range(t_max + 1, len(force) - 1):
        if not np.isfinite(force[i - 1]) or not np.isfinite(force[i]) or not np.isfinite(force[i + 1]):
            continue
        if force[i] <= force[i - 1] and force[i] < force[i + 1]:
            t_min = i
            break

    if t_min is None:
        # If no clear local minimum, don't truncate.
        return df, False

    post_disp = disp[t_min:]
    if not np.any(np.isfinite(post_disp)):
        return df, False

    # If bouncing never goes above d_max, keep full curve.
    if np.nanmax(post_disp) <= d_max:
        return df, False

    d_cut = displacement_multiplier * d_max
    if not np.isfinite(d_cut) or d_cut <= 0:
        return df, False

    # Truncate at first index where displacement exceeds d_cut.
    cut_idx = None
    for i in range(t_min, len(disp)):
        if np.isfinite(disp[i]) and disp[i] > d_cut:
            cut_idx = i
            break

    if cut_idx is None or cut_idx <= 0:
        return df, False

    return df.iloc[:cut_idx].reset_index(drop=True), True
    metadata_path = ACTIVE_CONFIG_DIR / 'sample_metadata.json'
    if not metadata_path.exists():
        return None
    try:
        with open(metadata_path, 'r') as f:
            _SAMPLE_METADATA_CACHE = json.load(f)
        return _SAMPLE_METADATA_CACHE
    except Exception:
        return None


def _read_and_clean_impact_csv(filepath: Path) -> Tuple[pd.DataFrame, bool]:
    """Clean an Impact dynamic test CSV.

    Input format (as exported):
      Row 1: column names
      Row 2: unit labels (Rows, ms, N, ...)
      Rows 3+: data, with several calculated columns blank until contact starts.

    Cleaning performed:
    - Remove the units row (row 2) and merge units into the column headers.
    - Drop all rows before the first row where calculated columns are all present.
    - Normalize numeric columns so the first contact row becomes 0.
    - Prepend an all-zeros row (required by downstream code expecting force to start at 0).
    """
    # Support both raw exports (with units row) and already-cleaned files.
    is_raw_export = _is_raw_impact_export(filepath)

    if not is_raw_export:
        try:
            df = pd.read_csv(filepath)
        except Exception:
            return pd.read_csv(filepath), False

        # Ensure numeric-ish columns are numeric
        for col in df.columns:
            converted = pd.to_numeric(df[col], errors='coerce')
            if converted.notna().any():
                df[col] = converted

        mutated = False
    else:
        with open(filepath, 'r', newline='') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            units = next(reader, None)

        if not header or not units:
            return pd.read_csv(filepath), False

        def _build_col(name: str, unit: str) -> str:
            name = (name or '').strip()
            unit = (unit or '').strip()
            if not unit:
                return name
            # Special-case force/displacement to match existing conventions.
            if name == 'Force':
                return 'Force (N normalized)'
            if name == 'Calculated displacement':
                return 'Calculated displacement (mm)'
            return f"{name} ({unit})"

        merged_cols = [_build_col(n, u) for n, u in zip(header, units)]

        # Read data rows (skip header + units row). The export may include a trailing comma,
        # producing an extra empty field. Parse via csv and truncate/pad to header width.
        data_rows: List[List[str]] = []
        num_cols = len(merged_cols)
        with open(filepath, 'r', newline='') as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            next(reader, None)  # units
            for row in reader:
                if row is None:
                    continue
                # Normalize row length
                if len(row) < num_cols:
                    row = row + [''] * (num_cols - len(row))
                elif len(row) > num_cols:
                    row = row[:num_cols]
                data_rows.append(row)

        df = pd.DataFrame(data_rows, columns=merged_cols)

        # Coerce numeric-ish columns to numeric (leave identifier/text columns intact)
        for col in df.columns:
            converted = pd.to_numeric(df[col], errors='coerce')
            # If conversion produced at least one number, keep it; else keep original.
            if converted.notna().any():
                df[col] = converted

        mutated = True

    # Identify the calculated columns that only start once contact begins
    required_bases = [
        'Calculated velocity',
        'Calculated energy',
        'Calculated displacement',
        'Calculated impulse',
    ]

    def _find_col(prefix: str) -> Optional[str]:
        for col in df.columns:
            if str(col).startswith(prefix):
                return col
        return None

    required_cols: List[str] = []
    for base in required_bases:
        col = _find_col(base)
        if col is None:
            # If the file is missing expected columns, do not mutate it.
            return pd.read_csv(filepath), False
        required_cols.append(col)

    # Drop rows before the first row where all calculated fields are present
    valid_mask = ~df[required_cols].isna().any(axis=1)
    if not bool(valid_mask.any()):
        # Nothing to clean (or malformed); treat as-is.
        return pd.read_csv(filepath), False

    first_valid_idx = int(valid_mask.idxmax())
    if first_valid_idx != 0:
        mutated = True
    df = df.loc[first_valid_idx:].reset_index(drop=True)

    # Normalize numeric columns so the first contact row is 0
    numeric_cols: List[str] = []
    for base in ['Time', 'Force', *required_bases]:
        col = _find_col(base)
        if col is not None:
            numeric_cols.append(col)

    baseline = df.loc[0, numeric_cols]
    for col in numeric_cols:
        if baseline[col] != 0:
            mutated = True
        df[col] = df[col] - baseline[col]

    # Also normalize Point ID if present
    if 'Point ID' in df.columns:
        try:
            df['Point ID'] = df['Point ID'] - df.loc[0, 'Point ID']
        except Exception:
            pass

    # Optionally add Strain (mm/mm) if we can find sample height in metadata
    disp_col = _find_col('Calculated displacement')
    if disp_col is not None:
        info = parse_filename(filepath.name)
        if info and info.get('type'):
            md = _load_sample_metadata()
            height = None
            if md and isinstance(md, dict):
                height = md.get('samples', {}).get(info['type'], {}).get('height')
            if height and isinstance(height, (int, float)) and height > 0:
                df['Strain (mm/mm)'] = df[disp_col] / float(height)

    # Create canonical alias columns used across the existing pipeline.
    # Many analysis routines index exact labels like df['(N normalized)'] and df['(mm)'].
    force_col = _find_col('Force')
    if force_col is not None:
        df['(N normalized)'] = df[force_col]

    if disp_col is not None:
        df['(mm)'] = df[disp_col]

    if 'Strain (mm/mm)' in df.columns:
        df['(mm/mm)'] = df['Strain (mm/mm)']

    # Apply end-of-contact truncation (dual-trigger) if possible.
    if force_col is not None and disp_col is not None:
        df, trimmed = _truncate_impact_end_of_contact(
            df,
            force_col=force_col,
            disp_col=disp_col,
            displacement_multiplier=IMPACT_DISPLACEMENT_CUTOFF_MULTIPLIER,
        )
        if trimmed:
            mutated = True

    return df, mutated


def _correct_breakage_strain(df: pd.DataFrame, config: PlotConfig, filepath: Path) -> Tuple[pd.DataFrame, bool]:
    """Correct strain data in breakage tests when extensometer becomes unreliable.
    
    Detects when strain stops increasing properly and recalculates strain as displacement/height
    from that point onwards. Extracts and saves the height value.
    
    Args:
        df: DataFrame with test data
        config: Plot configuration
        filepath: Path to the CSV file
        
    Returns:
        Tuple of (DataFrame with corrected strain data, bool indicating if corrections were made)
    """
    # Find strain and displacement columns
    strain_col = config.column_mappings.get('strain', '(mm/mm)')
    disp_col = config.column_mappings.get('displacement', '(mm)')
    
    if strain_col not in df.columns or disp_col not in df.columns:
        return df, False
    
    strain_data = df[strain_col].values
    disp_data = df[disp_col].values
    
    # Find the point where strain peaks (extensometer limit reached)
    max_strain_idx = np.argmax(strain_data)
    max_strain = strain_data[max_strain_idx]
    max_disp = disp_data[max_strain_idx]

    # Calculate height as displacement at maximum strain
    height = max_disp / max_strain

    # Detect the first strictly decreasing strain value after the peak
    unreliable_start = None
    for i in range(max_strain_idx + 1, len(strain_data)):
        if strain_data[i] < strain_data[i-1]:
            unreliable_start = i
            break

    corrections_made = unreliable_start is not None
    if corrections_made:
        # Recalculate strain from unreliable_start onwards as disp/height
        for i in range(unreliable_start, len(strain_data)):
            df.loc[i, strain_col] = disp_data[i] / height
    
    # Buffer height information for this sample
    info = parse_filename(filepath.name)
    if info:
        sample_type = info['type']
        heights_buffer[sample_type] = height
    
    return df, corrections_made


# ============================================================================
# Breakage Plots
# ============================================================================

def plot_breakage_shared(files_by_type: Dict[str, List[Tuple[Path, Dict]]], 
                         config: PlotConfig, 
                         out_dir: Path,
                         use_log: bool = False):
    """Create shared plot with all types for Breakage tests.
    
    Args:
        files_by_type: Dictionary mapping type -> list of (filepath, info)
        config: Plot configuration
        out_dir: Output directory
        use_log: If True, use log-scale for load
    """
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    # Use a clean white style for test plots (no grid/background)
    sns.set_style('white')
    
    col_strain = config.column_mappings['strain']
    col_load = config.column_mappings['load_log'] if use_log else config.column_mappings['load']
    
    # Determine which types share palettes
    palette_groups = {}  # palette_name -> list of types
    for group in config.type_groups:
        palette_groups.setdefault(group.palette_name, []).extend(group.types)
    
    # Track color assignment
    type_color_map = {}
    
    # Get types in config order
    ordered_types = []
    for group in config.type_groups:
        for t in group.types:
            if t in files_by_type and t not in ordered_types:
                ordered_types.append(t)
    # Add any remaining types not in config (shouldn't happen but just in case)
    for t in sorted(files_by_type.keys()):
        if t not in ordered_types:
            ordered_types.append(t)
    
    for type_name in ordered_types:
        file_list = files_by_type[type_name]
        palette = config.get_palette_for_type(type_name, use_representative=False)
        if palette is None:
            warnings.warn(f"No palette assigned for type {type_name}, using default gray")
            palette = config.palettes.get('gray', list(config.palettes.values())[0])
        
        # Determine color: if multiple types share palette, use different tones
        sharing_types = config.get_types_sharing_palette(palette.name)
        if len(sharing_types) > 1:
            # Use different tones for different types sharing same palette
            type_idx = sharing_types.index(type_name)
            color = palette.get_tone(type_idx)
        else:
            # Use medium tone for single type
            color = palette.get_medium()
        
        type_color_map[type_name] = color
        
        # Plot all samples of this type
        for i, (filepath, info) in enumerate(file_list):
            df = read_test_data(filepath, config)
            if df is None:
                continue
            
            # Find columns
            x_col = next((c for c in df.columns if col_strain in c), None)
            y_col = next((c for c in df.columns if col_load in c), None)
            
            if x_col is None or y_col is None:
                warnings.warn(f"Missing required columns in {filepath.name}")
                continue
            
            x = df[x_col].values
            y = df[y_col].values
            
            # Label only first sample of each type for legend
            label = type_name if i == 0 else None
            ax.plot(x, y, color=color, label=label, linewidth=1.5)
    
    ax.set_xlabel('Strain (-)')
    ylabel = 'Load (N)' if not use_log else 'Load (N) - log scale'
    ax.set_ylabel(ylabel)
    ax.set_title('Breakage Tests - All Types')
    ax.legend(loc='best', fontsize='small')
    
    suffix = '_log' if use_log else ''
    out_file = out_dir / f'breakage_shared{suffix}.png'
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()
    print(f"Saved: {out_file}")


def plot_breakage_individual(files_by_type: Dict[str, List[Tuple[Path, Dict]]], 
                             config: PlotConfig, 
                             out_dir: Path):
    """Create individual plots for each type with multiple samples.
    
    Only creates plots for types with more than one sample.
    """
    col_strain = config.column_mappings['strain']
    col_load = config.column_mappings['load']
    
    # Get types in config order
    ordered_types = []
    for group in config.type_groups:
        for t in group.types:
            if t in files_by_type and t not in ordered_types:
                ordered_types.append(t)
    # Add any remaining types not in config
    for t in sorted(files_by_type.keys()):
        if t not in ordered_types:
            ordered_types.append(t)
    
    for type_name in ordered_types:
        file_list = files_by_type[type_name]
        if len(file_list) <= 1:
            continue  # Skip types with only one sample
        
        palette = config.get_palette_for_type(type_name, use_representative=False)
        if palette is None:
            palette = config.palettes.get('gray', list(config.palettes.values())[0])
        
        plt.figure(figsize=(7, 5))
        ax = plt.gca()
        # Use white style for individual test plots to remove background grids
        sns.set_style('white')
        
        for i, (filepath, info) in enumerate(file_list):
            df = read_test_data(filepath, config)
            if df is None:
                continue
            
            x_col = next((c for c in df.columns if col_strain in c), None)
            y_col = next((c for c in df.columns if col_load in c), None)
            
            if x_col is None or y_col is None:
                continue
            
            x = df[x_col].values
            y = df[y_col].values
            
            # Use different tones for different samples
            color = palette.get_tone(i)
            label = f"{type_name}-{info['label']}"
            ax.plot(x, y, color=color, label=label, linewidth=1.5)
        
        ax.set_xlabel('Strain (-)')
        ax.set_ylabel('Load (N)')
        ax.set_title(f'Breakage Tests - {type_name}')
        ax.legend(loc='best', fontsize='small')
        
        out_file = out_dir / f'breakage_{type_name}.png'
        plt.tight_layout()
        plt.savefig(out_file, dpi=200)
        plt.close()
        print(f"Saved: {out_file}")


# ============================================================================
# Cycle Plots
# ============================================================================

def plot_cycle_per_type(files_by_type: Dict[str, List[Tuple[Path, Dict]]], 
                        config: PlotConfig, 
                        out_dir: Path):
    """Create one plot per type showing all cycle tests.
    
    Uses the palette assigned to each type with different tones for samples.
    """
    col_strain = config.column_mappings['strain']
    col_load = config.column_mappings['load']
    
    # Get types in config order
    ordered_types = []
    for group in config.type_groups:
        for t in group.types:
            if t in files_by_type and t not in ordered_types:
                ordered_types.append(t)
    # Add any remaining types not in config
    for t in sorted(files_by_type.keys()):
        if t not in ordered_types:
            ordered_types.append(t)
    
    for type_name in ordered_types:
        file_list = files_by_type[type_name]
        palette = config.get_palette_for_type(type_name, use_representative=False)
        if palette is None:
            palette = config.palettes.get('gray', list(config.palettes.values())[0])
        
        plt.figure(figsize=(7, 5))
        ax = plt.gca()
        # Use white style for cycle plots to remove background grids
        sns.set_style('white')
        
        for i, (filepath, info) in enumerate(file_list):
            df = read_test_data(filepath, config)
            if df is None:
                continue
            
            x_col = next((c for c in df.columns if col_strain in c), None)
            y_col = next((c for c in df.columns if col_load in c), None)
            
            if x_col is None or y_col is None:
                continue
            
            x = df[x_col].values
            y = df[y_col].values
            
            color = palette.get_tone(i)
            label = f"{type_name}-{info['label']}"
            ax.plot(x, y, color=color, label=label, linewidth=1.5)
        
        ax.set_xlabel('Strain (-)')
        ax.set_ylabel('Load (N)')
        ax.set_title(f'Cycle Tests - {type_name}')
        ax.legend(loc='best', fontsize='small')
        
        out_file = out_dir / f'cycle_{type_name}.png'
        plt.tight_layout()
        plt.savefig(out_file, dpi=200)
        plt.close()
        print(f"Saved: {out_file}")


# ============================================================================
# MultiCycles Plots
# ============================================================================

def plot_multicycle_individual(filepath: Path, 
                               info: Dict, 
                               config: PlotConfig, 
                               palette: ColorPalette,
                               out_dir: Path):
    """Plot individual multicycle test.
    
    - First cycle: second darker tone (index 1)
    - Intermediate cycles: lightest color with transparency
    - Last cycle: antagonist color
    """
    df = read_test_data(filepath, config)
    if df is None:
        return
    
    col_strain = config.column_mappings['strain']
    col_load = config.column_mappings['load']
    
    # Find columns first (before extracting cycles)
    x_col = next((c for c in df.columns if col_strain in c), None)
    y_col = next((c for c in df.columns if col_load in c), None)
    
    if x_col is None or y_col is None:
        warnings.warn(f"Missing required columns in {filepath.name}. Looking for strain:'{col_strain}', load:'{col_load}'")
        warnings.warn(f"Available columns: {df.columns.tolist()}")
        return
    
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    # Use white style for multicycle individual plots (no grid)
    sns.set_style('white')
    
    # Extract cycles using GetMultiCycleSections
    cycles = []
    remainder = df.copy()
    stop = False
    
    while stop is False:
        try:
            upload, download, remainder, stop = GetMultiCycleSections(remainder)
            
            # Combine upload and download for this cycle
            cycle_data = pd.concat([upload, download], ignore_index=True)
            cycles.append(cycle_data)

        except Exception as e:
            warnings.warn(f"Error processing multicycle {filepath.name}: {e}")
            break
    
    if not cycles:
        warnings.warn(f"No cycles found in {filepath.name}")
        return
    
    # Plot cycles
    for i, cycle_df in enumerate(cycles):
        if x_col not in cycle_df.columns or y_col not in cycle_df.columns:
            continue
        
        x = cycle_df[x_col].values
        y = cycle_df[y_col].values
        
        if i == 0:
            # First cycle: second darker tone (index 2)
            color = palette.get_tone(1)
            label = 'First cycle'
            alpha = 1.0
            linewidth = 2.0
            linestyle='-'
        elif i == len(cycles) - 1:
            # Last cycle: antagonist color
            color = palette.antagonist
            label = 'Last cycle'
            alpha = 1.0
            linewidth = 2.0
            linestyle='-'
        else:
            # Intermediate cycles: lightest tone with transparency
            color = palette.get_lightest()
            label = 'Middle cycles' if i == 1 else None  # Only label first middle cycle for legend
            alpha = 1.0
            linewidth = 2.0
            linestyle='--'
        
        ax.plot(x, y, color=color, label=label, linewidth=linewidth, alpha=alpha, linestyle=linestyle)
    
    ax.set_xlabel('Strain (-)')
    ax.set_ylabel('Load (N)')
    ax.set_title(f"MultiCycle Test - {info['type']}")
    ax.legend(loc='best', fontsize='small')
    #ax.grid(True, alpha=0.3)
    
    out_file = out_dir / f"multicycle_{info['full_name']}.png"
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()
    print(f"Saved: {out_file}")


def plot_multicycles(files_by_type: Dict[str, List[Tuple[Path, Dict]]], 
                     config: PlotConfig, 
                     out_dir: Path):
    """Process all multicycle tests - one plot per test file."""
    # Get types in config order
    ordered_types = []
    for group in config.type_groups:
        for t in group.types:
            if t in files_by_type and t not in ordered_types:
                ordered_types.append(t)
    # Add any remaining types not in config
    for t in sorted(files_by_type.keys()):
        if t not in ordered_types:
            ordered_types.append(t)
    
    for type_name in ordered_types:
        file_list = files_by_type[type_name]
        palette = config.get_palette_for_type(type_name, use_representative=False)
        if palette is None:
            palette = config.palettes.get('gray', list(config.palettes.values())[0])
        
        for filepath, info in file_list:
            plot_multicycle_individual(filepath, info, config, palette, out_dir)


# =========================================================================
# Impact Plots
# =========================================================================

def plot_impact_per_type(files_by_type: Dict[str, List[Tuple[Path, Dict]]],
                         config: PlotConfig,
                         out_dir: Path):
    """Create one plot per type showing all impact tests.

    Plots Force vs Calculated displacement.
    """
    col_disp = config.column_mappings['displacement']
    col_force = config.column_mappings['load']

    # Get types in config order
    ordered_types = []
    for group in config.type_groups:
        for t in group.types:
            if t in files_by_type and t not in ordered_types:
                ordered_types.append(t)
    for t in sorted(files_by_type.keys()):
        if t not in ordered_types:
            ordered_types.append(t)

    for type_name in ordered_types:
        file_list = files_by_type[type_name]

        def _energy_key(item: Tuple[Path, Dict]):
            _filepath, _info = item
            if not _info:
                return (float('inf'), _filepath.name)
            e = _info.get('energy_j')
            try:
                return (float(e), _filepath.name)
            except Exception:
                return (float('inf'), _filepath.name)

        # Plot in ascending energy order (lowest -> highest)
        file_list = sorted(file_list, key=_energy_key)
        palette = config.get_palette_for_type(type_name, use_representative=False)
        if palette is None:
            palette = config.palettes.get('gray', list(config.palettes.values())[0])

        plt.figure(figsize=(7, 5))
        ax = plt.gca()
        sns.set_style('white')

        for i, (filepath, info) in enumerate(file_list):
            df = read_test_data(filepath, config)
            if df is None:
                continue

            x_col = next((c for c in df.columns if col_disp in c), None)
            y_col = next((c for c in df.columns if col_force in c), None)
            if x_col is None or y_col is None:
                warnings.warn(f"Missing required columns in {filepath.name}")
                continue

            x = df[x_col].values
            y = df[y_col].values

            color = palette.get_tone(i)
            energy = info.get('energy_j') if info else None
            label = f"{energy}J" if energy else (info.get('label') if info else filepath.stem)
            if IMPACT_FADE_AFTER_MAX_FORCE:
                # Fade the curve segment after the maximum force.
                # We keep the pre-peak segment at full opacity (alpha=1.0) and
                # re-plot the post-peak segment with reduced alpha.
                y_numeric = pd.to_numeric(pd.Series(y), errors='coerce').to_numpy()
                if np.all(np.isnan(y_numeric)):
                    ax.plot(x, y, color=color, label=label, linewidth=1.5)
                else:
                    max_idx = int(np.nanargmax(y_numeric))
                    ax.plot(x[: max_idx + 1], y[: max_idx + 1], color=color, label=label, linewidth=1.5)
                    """if max_idx < len(x) - 1:
                        ax.plot(
                            x[max_idx:],
                            y[max_idx:],
                            color=color,
                            linewidth=1.5,
                            alpha=IMPACT_POST_MAX_ALPHA,
                            label='_nolegend_',
                        )"""
            else:
                ax.plot(x, y, color=color, label=label, linewidth=1.5)

        ax.set_xlabel('Displacement (mm)')
        ax.set_ylabel('Force (N)')
        ax.set_title(f'Impact Tests - {type_name}')
        ax.legend(loc='best', fontsize='small')

        out_file = out_dir / f'impact_{type_name}.png'
        plt.tight_layout()
        plt.savefig(out_file, dpi=200)
        plt.close()
        print(f"Saved: {out_file}")



# ============================================================================
# Main Orchestration
# ============================================================================

def main():
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    configs_dir = REPO_ROOT / 'configs'
    
    # Handle list palettes
    if args.list_palettes:
        from metatextile_mechanalyzer.plotting.plot_config import print_available_palettes
        print_available_palettes()
        return
    
    # Handle save default config
    if args.save_default_config is not None:
        from metatextile_mechanalyzer.plotting.plot_config import create_template_config
        config = create_template_config()
        # Create configs directory if it doesn't exist
        configs_dir.mkdir(parents=True, exist_ok=True)
        # Create the specific folder
        config_folder = configs_dir / args.save_default_config
        config_folder.mkdir(parents=True, exist_ok=True)
        # Save as plot_config.json in the folder
        output_path = config_folder / 'plot_config.json'
        config.save_to_json(output_path)
        print(f"Default configuration saved to: {output_path}")
        print(f"Configuration folder: {config_folder}")
        print("\nEdit this file to customize type groupings, color palettes, and data_folder.")
        print("Available palettes: gray, blue, pink, green, orange, purple, red, teal")
        print("Run --list-palettes to see all palette details.")
        return
    
    # Load configuration
    if args.config:
        config_path = Path(args.config)
        # Try absolute path first
        if not config_path.is_absolute():
            # Try as folder name first (configs/<case>/plot_config.json)
            if (configs_dir / args.config / 'plot_config.json').exists():
                config_path = configs_dir / args.config / 'plot_config.json'
            # Try configs folder with full filename
            elif (configs_dir / args.config).exists() and (configs_dir / args.config).is_file():
                config_path = configs_dir / args.config
            # Try relative to current working directory (folder)
            elif (Path.cwd() / args.config / 'plot_config.json').exists():
                config_path = Path.cwd() / args.config / 'plot_config.json'
            # Try relative to current working directory (file)
            elif (Path.cwd() / args.config).exists() and (Path.cwd() / args.config).is_file():
                config_path = Path.cwd() / args.config
            # Try relative to script directory (folder)
            elif (script_dir / args.config / 'plot_config.json').exists():
                config_path = script_dir / args.config / 'plot_config.json'
            # Try relative to script directory (file)
            elif (script_dir / args.config).exists() and (script_dir / args.config).is_file():
                config_path = script_dir / args.config
        
        if not config_path.exists() or not config_path.is_file():
            print(f"Error: Config file not found: {args.config}")
            print(f"Searched in:")
            print(f"  - {configs_dir / args.config / 'plot_config.json'}")
            print(f"  - {configs_dir / args.config}")
            print(f"  - {Path.cwd() / args.config / 'plot_config.json'}")
            print(f"  - {Path.cwd() / args.config}")
            print(f"  - {script_dir / args.config / 'plot_config.json'}")
            print(f"  - {script_dir / args.config}")
            return
        
        config = PlotConfig.load_from_json(config_path)
        print(f"Loaded configuration from: {config_path}")
    else:
        print("Error: --config argument is required")
        print("Use --save-default-config to create a template configuration file")
        return
    
    # Store active config directory for optional lookups (e.g., metadata in Impact cleaning)
    global ACTIVE_CONFIG_DIR

    # Determine base directory from config
    if config.data_folder:
        base = Path(config.data_folder)
        # If relative path, make it relative to repo root
        if not base.is_absolute():
            base = REPO_ROOT / base
    else:
        print("Error: data_folder not specified in configuration file")
        print("Please add 'data_folder' field to your config JSON")
        return
    
    if not base.exists():
        print(f"Error: Data directory does not exist: {base}")
        return
    
    print(f"Processing data in: {base}")
    
    # Configure fonts
    configure_plot_fonts(config)
    
    # Set up directory structure
    csvs_dir = base / 'csvs'
    breakage_dir = csvs_dir / 'Breakage'
    cycle_dir = csvs_dir / 'Cycle'
    multicycles_dir = csvs_dir / 'MultiCycles'
    impact_dir = csvs_dir / 'Impact'
    xlsx_path = base / 'results.xlsx'
    
    # Output directory - Changed from 'results_images' to 'results_analysis_1'
    output_dir = base / 'results_analysis_1'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Mark config dir now that config_path is finalized
    ACTIVE_CONFIG_DIR = config_path.parent
    
    # Process Breakage tests
    print("\n" + "="*60)
    print("Processing Breakage Tests")
    print("="*60)
    
    breakage_files = find_csv_files(breakage_dir)
    if breakage_files:
        breakage_by_type = group_files_by_type(breakage_files)
        breakage_by_type = filter_files_by_configured_types(breakage_by_type, config)
        print(f"Found {len(breakage_files)} Breakage files in {len(breakage_by_type)} configured types")
        
        breakage_out = output_dir / 'breakage'
        breakage_out.mkdir(exist_ok=True)
        
        if config.plot_types.get('breakage_shared_linear', True):
            plot_breakage_shared(breakage_by_type, config, breakage_out, use_log=False)
        
        if config.plot_types.get('breakage_shared_log', True):
            plot_breakage_shared(breakage_by_type, config, breakage_out, use_log=True)
        
        if config.plot_types.get('breakage_individual', True):
            plot_breakage_individual(breakage_by_type, config, breakage_out)
    else:
        print(f"No Breakage files found in {breakage_dir}")
    
    # Process Cycle tests
    print("\n" + "="*60)
    print("Processing Cycle Tests")
    print("="*60)
    
    cycle_files = find_csv_files(cycle_dir)
    if cycle_files:
        cycle_by_type = group_files_by_type(cycle_files)
        cycle_by_type = filter_files_by_configured_types(cycle_by_type, config)
        print(f"Found {len(cycle_files)} Cycle files in {len(cycle_by_type)} configured types")
        
        cycle_out = output_dir / 'cycle'
        cycle_out.mkdir(exist_ok=True)
        
        if config.plot_types.get('cycle_per_type', True):
            plot_cycle_per_type(cycle_by_type, config, cycle_out)
    else:
        print(f"No Cycle files found in {cycle_dir}")
    
    # Process MultiCycles tests
    print("\n" + "="*60)
    print("Processing MultiCycles Tests")
    print("="*60)
    
    multicycles_files = find_csv_files(multicycles_dir)
    if multicycles_files:
        multicycles_by_type = group_files_by_type(multicycles_files)
        multicycles_by_type = filter_files_by_configured_types(multicycles_by_type, config)
        print(f"Found {len(multicycles_files)} MultiCycles files in {len(multicycles_by_type)} configured types")
        
        multicycles_out = output_dir / 'multicycles'
        multicycles_out.mkdir(exist_ok=True)
        
        if config.plot_types.get('multicycle_individual', True):
            plot_multicycles(multicycles_by_type, config, multicycles_out)
    else:
        print(f"No MultiCycles files found in {multicycles_dir}")

    # Process Impact tests
    print("\n" + "="*60)
    print("Processing Impact Tests")
    print("="*60)

    impact_files = find_csv_files(impact_dir)
    if impact_files:
        impact_by_type = group_files_by_type(impact_files)
        impact_by_type = filter_files_by_configured_types(impact_by_type, config)
        print(f"Found {len(impact_files)} Impact files in {len(impact_by_type)} configured types")

        impact_out = output_dir / 'impact'
        impact_out.mkdir(exist_ok=True)

        if config.plot_types.get('impact_per_type', True):
            plot_impact_per_type(impact_by_type, config, impact_out)
    else:
        print(f"No Impact files found in {impact_dir}")
    
    # Update sample_metadata.json with extracted heights
    if heights_buffer:
        config_dir = config_path.parent
        sample_metadata_path = config_dir / 'sample_metadata.json'
        
        if sample_metadata_path.exists():
            try:
                with open(sample_metadata_path, 'r') as f:
                    sample_metadata = json.load(f)
                
                for sample_type, height in heights_buffer.items():
                    if sample_type in sample_metadata.get('samples', {}):
                        sample_metadata['samples'][sample_type]['height'] = height
                        print(f"Updated height for {sample_type}: {height} mm")
                    else:
                        print(f"Warning: Sample type {sample_type} not found in sample_metadata.json")
                
                with open(sample_metadata_path, 'w') as f:
                    json.dump(sample_metadata, f, indent=2)
                
                print(f"Updated sample_metadata.json with extracted heights")
            except Exception as e:
                print(f"Error updating sample_metadata.json: {e}")
        else:
            print(f"Warning: sample_metadata.json not found at {sample_metadata_path}")
    
    print("\n" + "="*60)
    print("Processing Complete!")
    print(f"All plots saved to: {output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
