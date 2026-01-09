"""
Output Folder Management

Utilities for creating and managing the analysis output folder structure.
"""

from pathlib import Path
from typing import Optional
from datetime import datetime

from metatextile_mechanalyzer.core.json_utils import load_json, save_json


def create_output_structure(
    base_output_folder: Path,
    categories: list = None
) -> dict:
    """
    Create standardized output folder structure.
    
    Structure:
        output_folder/
        ├── stiffness/
        ├── energy_and_recovery/
        ├── friction/
        └── metadata.json
    
    Parameters
    ----------
    base_output_folder : Path
        Base output folder path
    categories : list, optional
        Categories to create (default: ['stiffness', 'energy_and_recovery', 'friction'])
        
    Returns
    -------
    paths : dict
        Dictionary of created paths
    """
    if categories is None:
        categories = ['stiffness', 'energy_and_recovery', 'friction']
    
    # Create base folder
    base_output_folder.mkdir(parents=True, exist_ok=True)
    
    paths = {
        'base': base_output_folder
    }
    
    # Create category folders
    for category in categories:
        category_path = base_output_folder / category
        category_path.mkdir(exist_ok=True)
        paths[category] = category_path
    
    # Create metadata file
    metadata = {
        'created': datetime.now().isoformat(),
        'structure_version': '1.0',
        'categories': categories
    }
    
    metadata_file = base_output_folder / 'metadata.json'
    save_json(metadata, metadata_file, backup=False)
    
    return paths


def create_analysis_output_folder(
    base_output_folder: Path,
    category: str,
    analysis_name: str,
    create_plots_subfolder: bool = True,
    create_diagnostic_subfolder: bool = True
) -> dict:
    """
    Create output folder for a specific analysis.
    
    Structure:
        base_output_folder/category/analysis_name/
        ├── plots/              (publication-quality figures)
        ├── diagnostic_plots/   (detailed diagnostic visualizations)
        └── (analysis results will be saved here)
    
    Parameters
    ----------
    base_output_folder : Path
        Base output folder
    category : str
        Category name ('stiffness', 'energy_and_recovery', 'friction')
    analysis_name : str
        Analysis name (e.g., 'initial_modulus')
    create_plots_subfolder : bool
        Create plots/ subfolder (default: True)
    create_diagnostic_subfolder : bool
        Create diagnostic_plots/ subfolder (default: True)
        
    Returns
    -------
    paths : dict
        Dictionary with 'analysis', 'plots', and 'diagnostic_plots' paths
        
    Examples
    --------
    >>> paths = create_analysis_output_folder(
    ...     Path('output'),
    ...     'stiffness',
    ...     'initial_modulus'
    ... )
    >>> paths.keys()
    dict_keys(['analysis', 'plots', 'diagnostic_plots'])
    """
    # Create analysis folder
    analysis_folder = base_output_folder / category / analysis_name
    analysis_folder.mkdir(parents=True, exist_ok=True)
    
    paths = {
        'analysis': analysis_folder
    }
    
    # Create plots subfolder (publication-quality)
    if create_plots_subfolder:
        plots_folder = analysis_folder / 'plots'
        plots_folder.mkdir(exist_ok=True)
        paths['plots'] = plots_folder
    
    # Create diagnostic_plots subfolder (detailed diagnostics)
    if create_diagnostic_subfolder:
        diagnostic_folder = analysis_folder / 'diagnostic_plots'
        diagnostic_folder.mkdir(exist_ok=True)
        paths['diagnostic_plots'] = diagnostic_folder
    
    return paths


def get_analysis_output_folder(
    config_path: Path,
    category: str,
    analysis_name: str
) -> dict:
    """
    Get output folder paths for a specific analysis from config.
    
    Creates: {data_folder}/../{output_folder}/{category}/{analysis_name}/
    
    Example:
        data_folder: "data/case-1/output/csvs" (where CSVs are)
        output_folder: "results_analysis_2"
        Result: "data/case-1/output/results_analysis_2/stiffness/initial_modulus/"
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or folder containing it
    category : str
        Category name ('stiffness', 'energy_and_recovery', 'friction')
    analysis_name : str
        Analysis name (e.g., 'initial_modulus')
        
    Returns
    -------
    paths : dict
        Dictionary with 'analysis', 'plots', and 'diagnostic_plots' paths
    """
    # Ensure config_path points to the JSON file
    if config_path.is_dir():
        config_path = config_path / 'analysis_config.json'
    
    # Load config
    config = load_json(config_path)
    
    # Get base paths from config
    data_folder = Path(config['data_folder'])  # e.g., "data/case-1/output/csvs"
    output_folder_name = config.get('output_folder', 'results_analysis_2')
    
    # Make data_folder absolute if relative (relative to project root = cwd)
    if not data_folder.is_absolute():
        data_folder = Path.cwd() / data_folder
    
    # Output goes in parent of data_folder: {data_folder}/../{output_folder}
    # e.g., data/case-1/output/csvs -> data/case-1/output/results_analysis_2
    base_output = data_folder.parent / output_folder_name
    
    # Create the analysis-specific structure
    paths = create_analysis_output_folder(
        base_output,
        category,
        analysis_name
    )
    
    return paths


def save_figure(
    figure,
    output_folder: Path,
    filename: str,
    dpi: int = 300,
    format: str = 'png',
    diagnostic: bool = False
):
    """
    Save matplotlib figure to output folder.
    
    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to save
    output_folder : Path
        Output folder (can be 'plots' or 'diagnostic_plots' path)
    filename : str
        Filename (without extension)
    dpi : int
        DPI for raster formats (default: 300)
    format : str
        File format ('png', 'pdf', 'svg')
    diagnostic : bool
        If True and output_folder is base analysis folder, save to diagnostic_plots/
        (default: False, saves to plots/)
        
    Returns
    -------
    output_file : Path
        Path to saved file
        
    Examples
    --------
    >>> # Save publication figure
    >>> save_figure(fig, paths['plots'], 'bar_plot', dpi=300)
    
    >>> # Save diagnostic figure
    >>> save_figure(fig, paths['diagnostic_plots'], 'raw_data_check', dpi=150)
    """
    # Handle diagnostic flag
    if diagnostic and (output_folder / 'diagnostic_plots').exists():
        output_folder = output_folder / 'diagnostic_plots'
    
    if not filename.endswith(f'.{format}'):
        filename = f'{filename}.{format}'
    
    output_file = output_folder / filename
    
    figure.savefig(
        output_file,
        dpi=dpi,
        format=format,
        bbox_inches='tight'
    )
    
    return output_file
