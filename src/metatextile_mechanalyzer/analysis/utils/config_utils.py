"""
Configuration and Data Management Utilities

General utility functions for:
- Loading and managing configuration files
- Loading test data (CSV files)
- Getting plotting configurations

Note: Sample metadata functions have been moved to core/sample_metadata.py
      JSON utilities have been moved to core/json_utils.py
"""

from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd

from metatextile_mechanalyzer.core.json_utils import load_json, save_json


def GetSampleTypes(analysis_config_path: Path) -> List[str]:
    """
    Get sample types from sample_metadata.json in the order defined by representative_color_mapping.
    
    Parameters
    ----------
    analysis_config_path : Path
        Path to analysis_config.json
        
    Returns
    -------
    sample_types : list of str
        List of sample type identifiers (e.g., ['W6_100', 'AW6-2x2_100', ...])
        ordered according to representative_color_mapping
        
    Examples
    --------
    >>> config_path = Path('configs/case-1/analysis_config.json')
    >>> sample_types = GetSampleTypes(config_path)
    >>> print(sample_types)
    ['W6_100', 'AW6-2x2_100', 'AW6-3x3_100', 'AW6-4x4_100', 'AL6-4x4']
    """
    # Load analysis config
    analysis_config = load_json(analysis_config_path)
    
    # Get sample metadata path
    sample_metadata_path = Path(analysis_config['sample_metadata_path'])
    
    # Make path absolute if relative
    # Paths in config are relative to current working directory (project root)
    if not sample_metadata_path.is_absolute():
        sample_metadata_path = Path.cwd() / sample_metadata_path
    
    # Load sample metadata
    sample_metadata = load_json(sample_metadata_path)
    
    # Extract sample types in order from representative_color_mapping
    if 'representative_color_mapping' in sample_metadata:
        sample_types = list(sample_metadata['representative_color_mapping'].keys())
    else:
        # Fallback to samples keys order if no representative_color_mapping
        sample_types = list(sample_metadata['samples'].keys())
    
    return sample_types


def GetData(
    analysis_config_path: Path,
    test_type: str,
    organize_by_sample: bool = True
) -> Dict[str, List[Tuple[Path, pd.DataFrame]]]:
    """
    Get CSV data files for a specific test type, organized by sample type.
    
    Parameters
    ----------
    analysis_config_path : Path
        Path to analysis_config.json
    test_type : str
        Test type: 'Breakage', 'Cycle', or 'MultiCycles'
    organize_by_sample : bool
        If True, organize by sample type. If False, return flat list.
        
    Returns
    -------
    data : dict
        Dictionary with structure:
        {
            'W6_100': [(file_path, dataframe), ...],
            'AW6-2x2_100': [(file_path, dataframe), ...],
            ...
        }
        
    Examples
    --------
    >>> config_path = Path('configs/case-1/analysis_config.json')
    >>> data = GetData(config_path, 'Breakage')
    >>> for sample_type, files in data.items():
    ...     print(f"{sample_type}: {len(files)} files")
    """
    # Load analysis config
    analysis_config = load_json(analysis_config_path)
    
    # Get data folder
    data_folder = Path(analysis_config['data_folder'])
    
    # Make path absolute if relative
    if not data_folder.is_absolute():
        project_root = Path.cwd()  # Assume CWD is project root
        data_folder = project_root / data_folder
    
    # Validate test type
    valid_test_types = analysis_config.get('test_types', ['Breakage', 'Cycle', 'MultiCycles'])
    if test_type not in valid_test_types:
        raise ValueError(
            f"Invalid test_type: {test_type}. "
            f"Valid options: {valid_test_types}"
        )
    
    # Get test type folder
    test_folder = data_folder / test_type
    
    if not test_folder.exists():
        raise FileNotFoundError(f"Test folder not found: {test_folder}")
    
    # Get all CSV files
    csv_files = list(test_folder.glob("*.csv"))
    
    if len(csv_files) == 0:
        raise FileNotFoundError(f"No CSV files found in {test_folder}")
    
    if not organize_by_sample:
        # Return flat list
        data_list = []
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            data_list.append((csv_file, df))
        return {'all': data_list}
    
    # Organize by sample type
    data_by_sample = {}
    
    # Get sample types
    sample_types = GetSampleTypes(analysis_config_path)
    
    # Initialize dictionary
    for sample_type in sample_types:
        data_by_sample[sample_type] = []
    
    # Categorize files by sample type
    for csv_file in csv_files:
        filename = csv_file.name
        
        # Determine which sample type this file belongs to
        # Find the longest matching sample type to avoid partial matches
        matched_type = None
        max_match_length = 0
        for sample_type in sample_types:
            # Check if sample type is in filename
            if sample_type in filename:
                # Prefer longer matches to avoid partial matches
                if len(sample_type) > max_match_length:
                    matched_type = sample_type
                    max_match_length = len(sample_type)
        
        if matched_type:
            # Load CSV
            try:
                df = pd.read_csv(csv_file)
                data_by_sample[matched_type].append((csv_file, df))
            except Exception as e:
                print(f"Warning: Failed to load {csv_file.name}: {e}")
        else:
            print(f"Warning: Could not determine sample type for {filename}")
    
    # Remove empty sample types
    data_by_sample = {k: v for k, v in data_by_sample.items() if len(v) > 0}
    
    return data_by_sample


# ============================================================================
# Column Mappings and Test Types
# ============================================================================


def GetColumnMappings(analysis_config_path: Path) -> Dict[str, str]:
    """
    Get column name mappings from analysis_config.json.
    
    Parameters
    ----------
    analysis_config_path : Path
        Path to analysis_config.json
        
    Returns
    -------
    column_mappings : dict
        Dictionary mapping standard names to actual column names
        e.g., {'strain': '(mm/mm)', 'load': '(N normalized)', ...}
    """
    analysis_config = load_json(analysis_config_path)
    return analysis_config.get('column_mappings', {})


def GetTestTypes(analysis_config_path: Path) -> List[str]:
    """
    Get available test types from analysis_config.json.
    
    Parameters
    ----------
    analysis_config_path : Path
        Path to analysis_config.json
        
    Returns
    -------
    test_types : list of str
        List of test types (e.g., ['Breakage', 'Cycle', 'MultiCycles'])
    """
    analysis_config = load_json(analysis_config_path)
    return analysis_config.get('test_types', ['Breakage', 'Cycle', 'MultiCycles'])


def GetOutputFolder(analysis_config_path: Path) -> Path:
    """
    Get output folder path from analysis_config.json.
    
    Returns absolute path.
    
    Parameters
    ----------
    analysis_config_path : Path
        Path to analysis_config.json
        
    Returns
    -------
    output_folder : Path
        Absolute path to output folder
    """
    analysis_config = load_json(analysis_config_path)

    # Where the analysis routines actually write outputs:
    # - Most analysis code uses output_utils.get_analysis_output_folder(), which places
    #   outputs next to the CSV folder: {data_folder.parent}/{output_folder}/...
    # This function mirrors that behavior to avoid creating a stray repo-root
    # results folder when output_folder is a relative name like "results_analysis_2".

    data_folder = Path(analysis_config.get('data_folder', ''))
    output_folder = Path(analysis_config.get('output_folder', 'results_analysis_2'))

    # Make data_folder absolute if relative (relative to cwd = project root)
    if data_folder and not data_folder.is_absolute():
        data_folder = Path.cwd() / data_folder

    # If output_folder is absolute, respect it.
    # Otherwise, default to placing outputs next to the CSV folder.
    if not output_folder.is_absolute():
        if data_folder:
            output_folder = data_folder.parent / output_folder
        else:
            # Fallback for incomplete configs: keep previous behavior.
            output_folder = Path.cwd() / output_folder

    output_folder.mkdir(parents=True, exist_ok=True)
    return output_folder


def get_plot_style(analysis_config_path: Path) -> Dict[str, Any]:
    """
    Extract plot style configuration from analysis_config.json.
    
    This centralizes all plotting style parameters in one data structure
    that can be passed to all plotting functions for consistent styling.
    
    Parameters
    ----------
    analysis_config_path : Path
        Path to analysis_config.json
        
    Returns
    -------
    plot_style : dict
        Dictionary containing:
        - 'format': str - Plot file format for regular plots (e.g., 'png', 'pdf')
        - 'dpi': int - Resolution for regular plots
        - 'diagnostic_format': str - Plot file format for diagnostic plots
        - 'diagnostic_dpi': int - Resolution for diagnostic plots
        - 'font_family': str - Font family name
        - 'title_size': int - Title font size
        - 'label_size': int - Axis label font size
        - 'tick_size': int - Tick label font size
        - 'legend_size': int - Legend font size
        - 'figsize': tuple - Figure size (width, height) in inches
        
    Examples
    --------
    >>> config_path = Path('configs/case-1/analysis_config.json')
    >>> plot_style = get_plot_style(config_path)
    >>> print(plot_style['format'])
    'png'
    >>> print(plot_style['dpi'])
    300
    
    Notes
    -----
    This function provides default values if configuration properties are missing:
    - format/diagnostic_format: 'png'
    - dpi/diagnostic_dpi: 300
    - font_family: 'Helvetica'
    - title_size: 14
    - label_size: 12
    - tick_size: 10
    - legend_size: 10
    - figsize: (12, 9)
    """
    analysis_config = load_json(analysis_config_path)
    
    # Extract plot format and dpi for regular plots
    plot_format = analysis_config.get('plot_format', 'png')
    plot_dpi = analysis_config.get('plot_dpi', 300)
    
    # Extract plot format and dpi for diagnostic plots
    diagnostic_format = analysis_config.get('diagnostic_plot_format', 'png')
    diagnostic_dpi = analysis_config.get('diagnostic_plot_dpi', 300)
    
    # Extract font configuration
    font_config = analysis_config.get('font_config', {})
    
    # Build plot_style dictionary with all styling parameters
    plot_style = {
        'format': plot_format,
        'dpi': plot_dpi,
        'diagnostic_format': diagnostic_format,
        'diagnostic_dpi': diagnostic_dpi,
        'font_family': font_config.get('family', 'Helvetica'),
        'title_size': font_config.get('title_size', 14),
        'label_size': font_config.get('label_size', 12),
        'tick_size': font_config.get('tick_size', 10),
        'legend_size': font_config.get('legend_size', 10),
        'figsize': font_config.get('figsize', (12, 9))
    }
    
    return plot_style
