"""
JSON Utilities

Common functions for loading and saving JSON files.
"""

import json
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, Any, Union
from datetime import datetime


def load_json(file_path: Path) -> Dict:
    """Load JSON file.
    
    Parameters
    ----------
    file_path : Path
        Path to JSON file
        
    Returns
    -------
    data : dict
        Loaded JSON data
    """
    with open(file_path, 'r') as f:
        return json.load(f)


def save_json(data: Dict, file_path: Path, backup: bool = True):
    """
    Save JSON file with optional backup.
    
    Parameters
    ----------
    data : dict
        Data to save
    file_path : Path
        Path to save to
    backup : bool
        Create backup before saving (default: True)
    """
    if backup and file_path.exists():
        # Create backup with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = file_path.with_suffix(f'.json.bak_{timestamp}')
        shutil.copy2(file_path, backup_path)
    
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def convert_numpy_to_python(obj: Any) -> Any:
    """
    Recursively convert numpy types to native Python types for JSON serialization.
    
    This function handles numpy arrays, integers, floats, and nested structures
    (dicts, lists, tuples) containing numpy types.
    
    Parameters
    ----------
    obj : Any
        Object to convert (can be numpy array, dict, list, etc.)
        
    Returns
    -------
    converted : Any
        Object with all numpy types converted to Python native types
        
    Examples
    --------
    >>> import numpy as np
    >>> data = {'array': np.array([1, 2, 3]), 'value': np.float64(3.14)}
    >>> convert_numpy_to_python(data)
    {'array': [1, 2, 3], 'value': 3.14}
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_python(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_to_python(item) for item in obj]
    else:
        return obj


def save_analysis_results(
    results_dict: Dict[str, Any],
    output_folder: Path,
    filename: str = 'results.json',
    backup: bool = False,
    verbose: bool = True
) -> Path:
    """
    Save analysis results to JSON file with automatic numpy conversion.
    
    This is a convenience function that combines numpy conversion and JSON saving,
    commonly used across analysis modules.
    
    Parameters
    ----------
    results_dict : dict
        Dictionary containing analysis results (may include numpy types)
    output_folder : Path
        Folder where to save the results file
    filename : str, optional
        Name of the results file (default: 'results.json')
    backup : bool, optional
        Whether to create backup if file exists (default: False)
    verbose : bool, optional
        Whether to print confirmation message (default: True)
        
    Returns
    -------
    results_path : Path
        Path to the saved results file
        
    Examples
    --------
    >>> results = {'sample_A': {'metric': np.array([1, 2, 3])}}
    >>> save_analysis_results(results, Path('output/analysis'))
    Results saved to: output/analysis/results.json
    """
    # Ensure output folder exists
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Build full path
    results_path = output_folder / filename
    
    # Convert numpy types and save
    converted_results = convert_numpy_to_python(results_dict)
    
    if backup and results_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = results_path.with_suffix(f'.json.bak_{timestamp}')
        shutil.copy2(results_path, backup_path)
        if verbose:
            print(f"  Backup created: {backup_path.name}")
    
    with open(results_path, 'w') as f:
        json.dump(converted_results, f, indent=2)
    
    if verbose:
        print(f"Results saved to: {results_path}")
    
    return results_path
