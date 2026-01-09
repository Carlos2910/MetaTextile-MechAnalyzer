"""
Initial Modulus Extraction

Extract initial elastic modulus (E_init) from the linear elastic region
of stress-strain curves using linear regression.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from scipy.stats import linregress
from pathlib import Path

from metatextile_mechanalyzer.core.json_utils import load_json, save_json
from metatextile_mechanalyzer.core.sample_metadata import GetSampleMetadata, GetSampleTypeRepresentativeColor
from metatextile_mechanalyzer.analysis.utils.config_utils import get_plot_style
from metatextile_mechanalyzer.analysis.utils.plot_utils import create_statistical_plots
from metatextile_mechanalyzer.analysis.utils.output_utils import get_analysis_output_folder, save_figure


def run_initial_modulus_analysis(config_path: Path, verbose: bool = False) -> Dict:
    """
    Run initial modulus analysis: load from metadata and create plots.
    
    This function reads the effective_modulus values already stored in
    sample_metadata.json and creates statistical plots.
    
    Parameters
    ----------
    config_path : Path
        Path to analysis_config.json or config folder
    verbose : bool
        Print progress messages
        
    Returns
    -------
    results : dict
        Analysis results and plot paths
    """
    # Resolve config path
    if config_path.is_dir():
        config_file = config_path / 'analysis_config.json'
    else:
        config_file = config_path
    
    # Load configuration
    config = load_json(config_file)
    sample_metadata_path = Path(config['sample_metadata_path'])
    
    # Get sample types in order from representative_color_mapping
    sample_metadata = load_json(sample_metadata_path)
    color_mapping = sample_metadata.get('representative_color_mapping', {})
    sample_types = list(color_mapping.keys())
    
    if verbose:
        print(f"Sample types: {sample_types}")
    
    # Extract initial modulus data for each sample type
    values = []
    std_values = []
    for sample_type in sample_types:
        metadata = GetSampleMetadata(sample_type, sample_metadata_path)
        
        # Get effective_modulus and std
        E_init = metadata.get('effective_modulus', None)
        E_init_std = metadata.get('effective_modulus_std', 0.0)
        
        if E_init is None:
            print(f"⚠️  Warning: No effective_modulus found for {sample_type}")
            E_init = 0.0
        
        values.append(E_init)
        std_values.append(E_init_std)
        
        if verbose:
            print(f"  {sample_type}: {E_init:.2f} ± {E_init_std:.2f} MPa")
    
    values = np.array(values)
    std_values = np.array(std_values)
    
    # Get colors for each sample type
    colors = [GetSampleTypeRepresentativeColor(sample_metadata_path, st) for st in sample_types]
    
    # Get plot style configuration
    plot_style = get_plot_style(config_file)
    
    # Create plots
    if verbose:
        print("\nCreating plots...")
    
    figures = create_statistical_plots(
        sample_types=sample_types,
        values=values,
        std_values=std_values,
        colors=colors,
        ylabel='Initial Modulus, $E_{init}$ (MPa)',
        title_prefix='Initial Modulus',
        value_format='.1f',
        figsize=(10, 6),
        plot_style=plot_style,
        show_value_labels=True,
    )
    
    # Get output folders
    output_paths = get_analysis_output_folder(config_file, 'stiffness', 'initial_modulus')
    plots_folder = output_paths['plots']
    
    if verbose:
        print(f"Output folder: {output_paths['analysis']}")
    
    saved_plots = {}
    for plot_name, fig in figures.items():
        plot_path = save_figure(
            fig,
            plots_folder,
            plot_name,
            dpi=plot_style['dpi'],
            format=plot_style['format']
        )
        saved_plots[plot_name] = str(plot_path)
        
        if verbose:
            print(f"  Saved: {plot_path}")
    
    # Close figures to free memory
    import matplotlib.pyplot as plt
    plt.close('all')
    
    # Prepare results
    results = {
        'sample_types': sample_types,
        'values': values.tolist(),
        'std_values': std_values.tolist(),
        'plots': saved_plots,
        'statistics': {
            'mean': float(np.mean(values)),
            'std': float(np.std(values, ddof=1)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'n_samples': len(values)
        }
    }
    
    if verbose:
        print(f"\n✓ Initial modulus analysis complete")
        print(f"  Mean: {results['statistics']['mean']:.2f} MPa")
        print(f"  Std: {results['statistics']['std']:.2f} MPa")

    # Save results.json alongside plots for consistency with other analyses
    results_path = output_paths['analysis'] / 'results.json'
    save_json(results, results_path, backup=False)
    
    return results
