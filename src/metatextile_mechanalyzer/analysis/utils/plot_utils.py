"""
Plotting Utilities

Reusable plotting functions for creating statistical plots with values and deviations,
and scientific plots for comparing multi-sample data with normalized axes.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches, colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

from metatextile_mechanalyzer.core.json_utils import load_json
from metatextile_mechanalyzer.core.palette_database import (
    get_palette,
    get_representative_color as get_palette_representative_color,
)


def annotate_bar_values(
    fig: plt.Figure,
    *,
    plot_style: Dict,
    fmt: str = '{:.2f}',
) -> None:
    """Add numeric labels to a simple grouped bar plot."""

    if fig is None or not getattr(fig, 'axes', None):
        return

    ax = fig.axes[0]
    patches = [p for p in getattr(ax, 'patches', []) if hasattr(p, 'get_height')]
    if not patches:
        return

    xticks = getattr(ax, 'get_xticks', lambda: [])()
    n_groups = max(1, len(xticks))
    density = float(len(patches)) / float(n_groups)

    rotation = 90 if density > 3.0 else 0

    ylim = ax.get_ylim()
    y_min, y_max = float(ylim[0]), float(ylim[1])
    y_range = max(1e-12, (y_max - y_min))
    base_offset = (0.016 if density > 3.0 else 0.012) * y_range

    patches_sorted = sorted(patches, key=lambda p: float(p.get_x()) + float(p.get_width()) / 2.0)

    base_font = int(max(5, plot_style.get('tick_size', 10) - 2))
    font_size = int(max(5, min(base_font, 9)))
    if density > 4.0:
        font_size = int(max(5, font_size - 1))

    max_label_y = y_max
    for p in patches_sorted:
        height = float(p.get_height())
        if not np.isfinite(height):
            continue

        x = float(p.get_x()) + float(p.get_width()) / 2.0
        if height >= 0:
            y_text = height + base_offset
            va = 'bottom'
        else:
            y_text = height - base_offset
            va = 'top'

        try:
            label = fmt.format(height)
        except Exception:
            label = str(height)

        ax.text(
            x,
            y_text,
            label,
            ha='center',
            va=va,
            rotation=rotation,
            fontsize=font_size,
            fontfamily=plot_style.get('font_family', None),
            clip_on=True,
        )
        max_label_y = max(max_label_y, y_text)

    if max_label_y > y_max:
        ax.set_ylim(y_min, max_label_y + base_offset)

    try:
        ax.margins(y=0.12 if density > 3.0 else 0.08)
        fig.tight_layout()
    except Exception:
        pass


def create_statistical_plots(
    sample_types: List[str],
    values: np.ndarray,
    std_values: np.ndarray,
    colors: List[str],
    ylabel: str,
    title_prefix: str,
    value_format: str = '.1f',
    figsize: Tuple[int, int] = (8, 6),
    plot_style: Optional[Dict[str, Any]] = None,
    orientation: str = 'vertical',
    show_value_labels: bool = False
) -> Dict[str, plt.Figure]:
    """
    Create all statistical plots: bar (normal + log), box, and violin.
    
    Returns a dictionary of figure objects that the caller should close after use.
    
    Parameters
    ----------
    sample_types : list of str
        Sample type labels for x-axis
    values : np.ndarray
        Mean values for each sample type
    std_values : np.ndarray
        Standard deviation for each sample type. If None, only bar plots are created.
    colors : list of str
        Color for each sample type (hex codes)
    ylabel : str
        Label for y-axis (e.g., 'Initial Modulus, $E_{init}$ (MPa)')
    title_prefix : str
        Prefix for plot titles (e.g., 'Initial Modulus')
    value_format : str
        Format string for value labels (default: '.1f')
    figsize : tuple
        Figure size (width, height) in inches
    plot_style : dict, optional
        Plot styling configuration with keys: 'font_family', 'title_size',
        'label_size', 'tick_size', 'legend_size'. If None, uses defaults.
    orientation : str
        'horizontal' or 'vertical' - controls bar plot orientation (default: 'vertical')
    show_value_labels : bool
        Whether to display value labels (mean ± std) on the bars (default: False)
        
    Returns
    -------
    dict
        Dictionary mapping plot names to figure objects:
        'bar', 'bar_log', 'box', 'box_log', 'violin', 'violin_log'
        
    Examples
    --------
    >>> from metatextile_mechanalyzer.analysis.utils.config_utils import get_plot_style
    >>> plot_style = get_plot_style(config_path)
    >>> figures = create_statistical_plots(
    ...     sample_types=['W6_100', 'AW6-2x2_100'],
    ...     values=np.array([1.5, 2.3]),
    ...     std_values=np.array([0.2, 0.3]),
    ...     colors=['#C0C0C0', '#66BBC9'],
    ...     ylabel='Initial Modulus (MPa)',
    ...     title_prefix='Initial Modulus',
    ...     plot_style=plot_style,
    ...     orientation='horizontal'
    ... )
    >>> for name, fig in figures.items():
    ...     fig.savefig(f'{name}.png')
    ...     plt.close(fig)
    """
    figures = {}
    
    # Bar plot - normal scale
    figures['bar'] = _create_bar_plot(
        sample_types, values, std_values, colors,
        ylabel, title_prefix, value_format, figsize, log_scale=False, 
        plot_style=plot_style, orientation=orientation, show_value_labels=show_value_labels
    )
    
    # Bar plot - log scale
    figures['bar_log'] = _create_bar_plot(
        sample_types, values, std_values, colors,
        ylabel, title_prefix, value_format, figsize, log_scale=True, 
        plot_style=plot_style, orientation=orientation, show_value_labels=show_value_labels
    )
    
    # Only create box and violin plots if std_values is not None or different from 0
    if std_values is not None and np.any(std_values != 0):
        # Box plot - normal scale
        figures['box'] = _create_box_plot(
            sample_types, values, std_values, colors,
            ylabel, title_prefix, figsize, log_scale=False, plot_style=plot_style
        )
        
        # Box plot - log scale
        figures['box_log'] = _create_box_plot(
            sample_types, values, std_values, colors,
            ylabel, title_prefix, figsize, log_scale=True, plot_style=plot_style
        )
        
        # Violin plot - normal scale
        figures['violin'] = _create_violin_plot(
            sample_types, values, std_values, colors,
            ylabel, title_prefix, figsize, log_scale=False, plot_style=plot_style
        )
        
        # Violin plot - log scale
        figures['violin_log'] = _create_violin_plot(
            sample_types, values, std_values, colors,
            ylabel, title_prefix, figsize, log_scale=True, plot_style=plot_style
        )
    
    return figures


def _create_bar_plot(
    sample_types: List[str],
    values: np.ndarray,
    std_values: np.ndarray,
    colors: List[str],
    ylabel: str,
    title_prefix: str,
    value_format: str,
    figsize: Tuple[int, int],
    log_scale: bool = False,
    plot_style: Optional[Dict[str, Any]] = None,
    orientation: str = 'horizontal',
    show_value_labels: bool = False
) -> plt.Figure:
    """Create bar plot with error bars.
    
    Parameters
    ----------
    orientation : str
        'horizontal' for horizontal bars (default) or 'vertical' for vertical bars
    """
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 10
        }
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x_pos = np.arange(len(sample_types))
    
    if orientation == 'horizontal':
        # Horizontal bars
        bars = ax.barh(
            x_pos,
            values,
            xerr=std_values if std_values is not None else None,
            color=colors,
            capsize=5,
            edgecolor='black',
            linewidth=1.5
        )
        
        ax.set_ylabel('Sample Type', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_xlabel(ylabel + (' (log scale)' if log_scale else ''), 
                      fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_yticks(x_pos)
        ax.set_yticklabels(sample_types, fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
        ax.tick_params(axis='x', labelsize=plot_style['tick_size'])
        ax.invert_yaxis()
        
        if log_scale:
            ax.set_xscale('log')
        
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        if show_value_labels:
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, values)):
                std = std_values[i] if std_values is not None else 0
                offset = 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0]) if not log_scale else 0.1 * val
                label = f'{val:{value_format}} ± {std:{value_format}}' if std > 0 else f'{val:{value_format}}'
                ax.text(val + std + offset, bar.get_y() + bar.get_height()/2, label, 
                        ha='left', va='center', fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
            
            # Adjust xlim to fit labels
            max_x = max(values + (std_values if std_values is not None else np.zeros_like(values)))
            ax.set_xlim(right=max_x * 1.1 if not log_scale else ax.get_xlim()[1] * 1.1)
    else:
        # Vertical bars
        bars = ax.bar(
            x_pos,
            values,
            yerr=std_values if std_values is not None else None,
            color=colors,
            capsize=5,
            edgecolor='black',
            linewidth=1.5
        )
        
        ax.set_xlabel('Sample Type', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_ylabel(ylabel + (' (log scale)' if log_scale else ''), 
                      fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(sample_types, rotation=45, ha='right', 
                           fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
        ax.tick_params(axis='y', labelsize=plot_style['tick_size'])
        
        if log_scale:
            ax.set_yscale('log')
        
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, values)):
            std = std_values[i] if std_values is not None else 0
            offset = 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]) if not log_scale else 0.1 * val
            label = f'{val:{value_format}} ± {std:{value_format}}' if std > 0 else f'{val:{value_format}}'
            ax.text(bar.get_x() + bar.get_width()/2, val + std + offset, label, 
                    ha='center', va='bottom', fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
        
        # Adjust ylim to fit labels
        max_y = max(values + (std_values if std_values is not None else np.zeros_like(values)))
        ax.set_ylim(top=max_y * 1.1 if not log_scale else ax.get_ylim()[1] * 1.1)
    
    ax.set_title(f"{title_prefix}{ '(Log Scale)' if log_scale else ''}", 
                 fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    
    plt.tight_layout()
    return fig


def _create_box_plot(
    sample_types: List[str],
    values: np.ndarray,
    std_values: np.ndarray,
    colors: List[str],
    ylabel: str,
    title_prefix: str,
    figsize: Tuple[int, int],
    log_scale: bool = False,
    plot_style: Optional[Dict[str, Any]] = None
) -> plt.Figure:
    """Create box plot showing distribution."""
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 10
        }
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create synthetic data for box plot (mean ± std)
    box_data = []
    for val, std in zip(values, std_values):
        # Create simple distribution: [mean-std, mean, mean+std]
        box_data.append([val - std, val, val + std])
    
    bp = ax.boxplot(
        box_data,
        labels=sample_types,
        patch_artist=True,
        widths=0.6
    )
    
    # Color boxes
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('black')
        patch.set_linewidth(1.5)
    
    # Style whiskers, caps, and medians
    for element in ['whiskers', 'caps', 'medians']:
        for item in bp[element]:
            item.set_color('black')
            item.set_linewidth(1.5)
    
    ax.set_xlabel('Sample Type', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_ylabel(ylabel + (' (log scale)' if log_scale else ''), 
                  fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_title(f'{title_prefix} Distribution by Sample Type{" (Log Scale)" if log_scale else ""}', 
                 fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig


def _create_violin_plot(
    sample_types: List[str],
    values: np.ndarray,
    std_values: np.ndarray,
    colors: List[str],
    ylabel: str,
    title_prefix: str,
    figsize: Tuple[int, int],
    log_scale: bool = False,
    plot_style: Optional[Dict[str, Any]] = None
) -> plt.Figure:
    """Create violin plot showing distribution."""
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 10
        }
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create synthetic data for violin plot (normal distribution)
    violin_data = []
    positions = []
    for i, (val, std) in enumerate(zip(values, std_values)):
        # Create synthetic normal distribution
        if std > 0:
            samples = np.random.normal(val, std, 100)
        else:
            samples = np.full(100, val)
        violin_data.append(samples)
        positions.append(i + 1)
    
    parts = ax.violinplot(
        violin_data,
        positions=positions,
        widths=0.7,
        showmeans=True,
        showmedians=True
    )
    
    # Color violins
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_edgecolor('black')
        pc.set_linewidth(1.5)
    
    # Style mean and median lines
    for partname in ['cmeans', 'cmedians']:
        if partname in parts:
            parts[partname].set_edgecolor('black')
            parts[partname].set_linewidth(2)
    
    ax.set_xlabel('Sample Type', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_ylabel(ylabel + (' (log scale)' if log_scale else ''), 
                  fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_title(f'{title_prefix} Distribution by Sample Type{" (Violin Plot)" if not log_scale else " (Violin Plot, Log Scale)"}', 
                 fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax.set_xticks(positions)
    ax.set_xticklabels(sample_types, rotation=45, ha='right', 
                       fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
    ax.tick_params(axis='y', labelsize=plot_style['tick_size'])
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    return fig

## Add deviation shadow

def create_zoom_figure(
    fig: plt.Figure,
    ax: plt.Axes,
    max_x: float,
    max_y: float,
    min_x: float = 0,
    min_y: float = 0,
    xlabel: str = '',
    ylabel: str = '',
    plot_style: Dict = None,
    figsize: Tuple[float, float] = (8, 6)
) -> plt.Figure:
    """
    Create a separate zoom figure showing a region of interest.
    
    This function creates a new figure that shows a zoomed-in view of the data
    from the specified min to max limits.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The main figure (not used, kept for API compatibility)
    ax : matplotlib.axes.Axes
        The main axes object containing the data to zoom into
    max_x : float
        Maximum X value for the zoom region
    max_y : float
        Maximum Y value for the zoom region
    min_x : float, optional
        Minimum X value for the zoom region. Default is 0.
    min_y : float, optional
        Minimum Y value for the zoom region. Default is 0.
    xlabel : str, optional
        X-axis label for the zoom plot. Default is empty string.
    ylabel : str, optional
        Y-axis label for the zoom plot. Default is empty string.
    plot_style : Dict, optional
        Plot styling configuration with keys: 'font_family', 'label_size', 
        'title_size', 'tick_size', 'legend_size'.
        If None, uses defaults.
    figsize : Tuple[float, float], optional
        Figure size (width, height) in inches. Default is (8, 6).
        
    Returns
    -------
    fig_zoom : matplotlib.figure.Figure
        The new figure object for the zoomed region
        
    Notes
    -----
    The zoom figure will only display the x and y axis labels without a title.
    All data from the main axes is copied to the zoom figure.
    
    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, y)
    >>> fig_zoom = create_zoom_figure(fig, ax, max_x=10, max_y=5, 
    ...                               xlabel='X', ylabel='Y')
    >>> # With custom min values
    >>> fig_zoom = create_zoom_figure(fig, ax, min_x=2, max_x=10, 
    ...                               min_y=1, max_y=5, xlabel='X', ylabel='Y')
    """
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'label_size': 12,
            'tick_size': 10
        }
    
    # Create new figure for zoom
    fig_zoom, ax_zoom = plt.subplots(figsize=figsize)
    
    # Copy all line and scatter plot data from main axes to zoom figure
    for line in ax.get_lines():
        xdata = line.get_xdata()
        ydata = line.get_ydata()
        ax_zoom.plot(xdata, ydata, 
                    color=line.get_color(),
                    linestyle=line.get_linestyle(),
                    linewidth=line.get_linewidth(),
                    alpha=line.get_alpha(),
                    marker=line.get_marker(),
                    markersize=line.get_markersize(),
                    markerfacecolor=line.get_markerfacecolor(),
                    markeredgecolor=line.get_markeredgecolor(),
                    markeredgewidth=line.get_markeredgewidth(),
                    label=line.get_label())
    
    # Copy scatter plots
    for collection in ax.collections:
        offsets = collection.get_offsets()
        if len(offsets) > 0:
            try:
                facecolors = collection.get_facecolors()
                edgecolors = collection.get_edgecolors()
                sizes = collection.get_sizes()
                
                ax_zoom.scatter(offsets[:, 0], offsets[:, 1],
                              c=facecolors if len(facecolors) > 0 else None,
                              edgecolors=edgecolors if len(edgecolors) > 0 else None,
                              s=sizes if len(sizes) > 0 else 20,
                              alpha=collection.get_alpha())
            except:
                pass
    
    # Set zoom limits
    ax_zoom.set_xlim(min_x, max_x)
    ax_zoom.set_ylim(min_y, max_y)
    
    # Set labels (no title for zoom plot)
    if xlabel:
        ax_zoom.set_xlabel(xlabel, 
                          fontsize=plot_style['label_size'], 
                          fontfamily=plot_style['font_family'])
    if ylabel:
        ax_zoom.set_ylabel(ylabel, 
                          fontsize=plot_style['label_size'], 
                          fontfamily=plot_style['font_family'])
    
    # Configure tick labels
    ax_zoom.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    # Add grid
    ax_zoom.grid(True, alpha=0.3, linestyle='--')
    
    # Add legend if there are labeled lines
    handles, labels = ax_zoom.get_legend_handles_labels()
    if handles and labels and any(label and not label.startswith('_') for label in labels):
        ax_zoom.legend(fontsize=plot_style.get('legend_size', 10), loc='best')
    
    plt.tight_layout()
    return fig_zoom


def _plot_XY_data(
    x_data_dict: Dict[str, np.ndarray],
    y_data_dict: Dict[str, np.ndarray],
    sample_colors: Dict[str, str],
    xlabel: str = 'X Data',
    ylabel: str = 'Y Data',
    title: str = 'Data Plot',
    figsize: Tuple[int, int] = (12, 5),
    x_log_scale: bool = False,
    y_log_scale: bool = False,
    plot_style: str = 'default',
    y_std_dict: Optional[Dict[str, np.ndarray]] = None,
    fill_below: bool = False,
    create_zoom: bool = False,
    zoom_max_x: float = None,
    zoom_max_y: float = None,
    zoom_min_x: float = 0,
    zoom_min_y: float = 0
) -> Union[plt.Figure, Tuple[plt.Figure, plt.Figure]]:
    """
    Create curve plot without normalization and without reference bar (general-purpose function).
    
    Internal function to create a simple plot with X and Y data as provided, 
    without any normalization or reference panels.
    
    Parameters
    ----------
    x_data_dict : dict
        Dictionary {sample_name: x_array} with X data for each sample
    y_data_dict : dict
        Dictionary {sample_name: y_array} with Y data for each sample
    sample_colors : dict
        Dictionary {sample_name: color} with colors for each sample
    xlabel : str
        Label for X-axis
    ylabel : str
        Label for Y-axis
    title : str
        Plot title
    figsize : tuple
        Figure size (width, height)
    x_log_scale : bool
        If True, use logarithmic X-axis scale
    y_log_scale : bool
        If True, use logarithmic Y-axis scale
    plot_style : dict, optional
        Plot styling configuration. If None, uses defaults.
    y_std_dict : dict, optional
        Dictionary {sample_name: y_std_array} with Y standard deviation for each sample
        If provided, adds shaded error bands around curves
    fill_below : bool, optional
        If True, fill the area below each curve. Default is False.
    create_zoom : bool, optional
        If True, creates a separate zoom figure. Default is False.
    zoom_max_x : float, optional
        Maximum X value for zoom region. Required if create_zoom is True.
    zoom_max_y : float, optional
        Maximum Y value for zoom region. Required if create_zoom is True.
    zoom_min_x : float, optional
        Minimum X value for zoom region. Default is 0.
    zoom_min_y : float, optional
        Minimum Y value for zoom region. Default is 0.
        
    Returns
    -------
    fig : Figure or Tuple[Figure, Figure]
        If create_zoom is False: returns just the main matplotlib figure
        If create_zoom is True: returns tuple (main_figure, zoom_figure)
        
    Notes
    -----
    This is a general-purpose function that can be used for any curve comparison
    without normalization. Unlike _plot_normalized_with_reference, this plots
    the actual values without scaling and without a reference panel.
    """
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 10
        }
    
    # Create simple figure without reference panel
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot curves (maintain order from sample_colors dict)
    for sample_name in sample_colors.keys():
        if sample_name not in x_data_dict or sample_name not in y_data_dict:
            continue
        
        x_data = x_data_dict[sample_name]
        y_data = y_data_dict[sample_name]
        color = sample_colors[sample_name]
        
        # Plot the curve
        ax.plot(x_data, y_data, color=color, linewidth=2, label=sample_name)
        
        # Add standard deviation band if provided
        if y_std_dict and sample_name in y_std_dict:
            y_std = y_std_dict[sample_name]
            ax.fill_between(x_data, y_data - y_std, y_data + y_std, 
                           alpha=0.2, color=color)
        
        # Fill below curve if requested
        if fill_below:
            ax.fill_between(x_data, y_data, alpha=0.3, color=color)
    
    ax.set_xlabel(xlabel + (' (log scale)' if x_log_scale else ''), 
                 fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_ylabel(ylabel + (' (log scale)' if y_log_scale else ''), 
                 fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_title(title + (' (Log Scale)' if y_log_scale or x_log_scale else ''), 
                 fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax.legend(loc='best', fontsize=plot_style['legend_size'])
    ax.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    if x_log_scale:
        ax.set_xscale('log')
    if y_log_scale:
        ax.set_yscale('log')
    
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    # Create zoom figure if requested
    if create_zoom and zoom_max_x is not None and zoom_max_y is not None:
        fig_zoom = create_zoom_figure(
            fig, ax, zoom_max_x, zoom_max_y,
            min_x=zoom_min_x, min_y=zoom_min_y,
            xlabel=xlabel, ylabel=ylabel,
            plot_style=plot_style
        )
        return fig, fig_zoom

    return fig


def _plot_normalized_with_reference(
    x_data_dict: Dict[str, np.ndarray],
    y_data_dict: Dict[str, np.ndarray],
    sample_colors: Dict[str, str],
    xlabel: str = 'Strain',
    ylabel: str = 'Stress',
    title: str = 'Stress-Strain Curve',
    figsize: Tuple[int, int] = (12, 5),
    x_log_scale: bool = False,
    y_log_scale: bool = False,
    plot_style: str = 'default',
    y_std_dict: Optional[Dict[str, np.ndarray]] = None,
    fill_below: bool = False,
    add_reference_plot: bool = True,
    reference_label: str = 'Max Value',
    create_zoom: bool = False,
    zoom_max_x: float = None,
    zoom_max_y: float = None,
    zoom_min_x: float = 0,
    zoom_min_y: float = 0
) -> Union[plt.Figure, Tuple[plt.Figure, plt.Figure]]:
    """
    Create normalized curve plot with reference bar (general-purpose function).
    
    Internal function to create a plot with X-axis normalized to [0,1] and a 
    vertical bar plot on the right showing actual max X values for each sample.
    
    Parameters
    ----------
    x_data_dict : dict
        Dictionary {sample_name: x_array} with X data for each sample
    y_data_dict : dict
        Dictionary {sample_name: y_array} with Y data for each sample
    sample_colors : dict
        Dictionary {sample_name: color} with colors for each sample
    xlabel : str
        Label for X-axis
    ylabel : str
        Label for Y-axis
    title : str
        Plot title
    figsize : tuple
        Figure size (width, height)
    x_log_scale : bool
        If True, use logarithmic X-axis scale
    y_log_scale : bool
        If True, use logarithmic Y-axis scale
    plot_style : dict, optional
        Plot styling configuration. If None, uses defaults.
    fill_below : bool, optional
        If True, fill the area below each curve. Default is False.
    add_reference_plot : bool, optional
        If True, add a reference bar plot on the right showing actual max X values.
    reference_label : str, optional
        Label for the reference plot. Default is 'Max Value'.
    create_zoom : bool, optional
        If True, creates a separate zoom figure. Default is False.
    zoom_max_x : float, optional
        Maximum X value for zoom region. Required if create_zoom is True.
    zoom_max_y : float, optional
        Maximum Y value for zoom region. Required if create_zoom is True.
    zoom_min_x : float, optional
        Minimum X value for zoom region. Default is 0.
    zoom_min_y : float, optional
        Minimum Y value for zoom region. Default is 0.
        
    Returns
    -------
    fig : Figure or Tuple[Figure, Figure]
        If create_zoom is False: returns just the main matplotlib figure
        If create_zoom is True: returns tuple (main_figure, zoom_figure)
        
    Notes
    -----
    This is a general-purpose function that can be used for any normalized
    curve comparison. The right panel shows actual max values to provide
    context for the normalized data.
    """
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 10
        }
    
    # Create figure with GridSpec for main plot and reference bar
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 20, wspace=0.3)
    if add_reference_plot:
        ax_main = fig.add_subplot(gs[0, :17])
        ax_ref = fig.add_subplot(gs[0, 18:])
    else:
        ax_main = fig.add_subplot(gs[0, :])
        ax_ref = None
    
    # Get max X values for each sample
    max_x_values = {name: np.max(x_data) for name, x_data in x_data_dict.items()}
    global_max_x = max(max_x_values.values())
    
    # Plot normalized curves (maintain order from sample_colors dict)
    for sample_name in sample_colors.keys():
        if sample_name not in x_data_dict or sample_name not in y_data_dict:
            continue
        
        x_data = x_data_dict[sample_name]
        y_data = y_data_dict[sample_name]
        color = sample_colors[sample_name]
        
        # Normalize X to [0, 1]
        x_norm = x_data / np.max(x_data)
        
        ax_main.plot(x_norm, y_data, color=color, linewidth=2, 
                    label=sample_name)
        
        # Fill below curve if requested
        if fill_below:
            ax_main.fill_between(x_norm, y_data, alpha=0.3, color=color)
    
    ax_main.set_xlabel(xlabel + (' (log scale)' if x_log_scale else ''), fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax_main.set_ylabel(ylabel + (' (log scale)' if y_log_scale else ''), fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax_main.set_title(title + (' (Log Scale)' if y_log_scale or x_log_scale else ''), 
                      fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax_main.legend(loc='best', fontsize=plot_style['legend_size'])
    #ax_main.grid(True, alpha=0.3)
    ax_main.set_xlim(0, 1)
    ax_main.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    if x_log_scale:
        ax_main.set_xscale('log')
    if y_log_scale:
        ax_main.set_yscale('log')
    
    # Create reference bar plot showing max X values (right to left, labels on right)
    sorted_samples = sorted(max_x_values.items(), key=lambda x: x[1], reverse=True)
    y_positions = np.arange(len(sorted_samples))
    
    # Get max value for positioning logic
    max_max_val = max(max_x_values.values()) if max_x_values else 1.0
    
    if ax_ref is None:
        # Create zoom figure if requested
        if create_zoom and zoom_max_x is not None and zoom_max_y is not None:
            fig_zoom = create_zoom_figure(
                fig, ax_main, zoom_max_x, zoom_max_y,
                min_x=zoom_min_x, min_y=zoom_min_y,
                xlabel=xlabel, ylabel=ylabel,
                plot_style=plot_style
            )
            return fig, fig_zoom
        return fig
    
    for i, (sample_name, max_val) in enumerate(sorted_samples):
        color = sample_colors.get(sample_name, '#888888')
        # Use actual max_val (not normalized)
        ax_ref.barh(i, max_val, color=color, edgecolor='black', linewidth=1)
        
        # Position text - inside bar if large enough, outside if too small
        if max_val >= max_max_val*0.5:
            # Large bar: label inside, centered, white text
            label_x = max_val * 0.8
            label_ha = 'center'
            label_color = 'black'
        else:
            # Small bar: label outside to the right, black text
            label_x = max_val + (max_max_val * 0.05)
            label_ha = 'left'
            label_color = 'black'
        
        ax_ref.text(label_x, i, f'{max_val:.3f}', va='center', ha=label_ha,
                   fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'],
                   color=label_color, rotation=90)
    
    # Place y-axis labels on the right
    ax_ref.yaxis.tick_right()
    ax_ref.yaxis.set_label_position('right')
    ax_ref.set_yticks(y_positions)
    ax_ref.set_yticklabels([name for name, _ in sorted_samples], 
                           fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
    ax_ref.set_xlabel(reference_label, fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax_ref.set_title('Range', fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    
    ax_ref.invert_yaxis()
    ax_ref.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    try:
        plt.tight_layout()
    except:
        pass  # Ignore tight_layout errors with complex subplot layouts
    
    # Create zoom figure if requested
    if create_zoom and zoom_max_x is not None and zoom_max_y is not None:
        fig_zoom = create_zoom_figure(
            fig, ax_main, zoom_max_x, zoom_max_y,
            min_x=zoom_min_x, min_y=zoom_min_y,
            xlabel=xlabel, ylabel=ylabel,
            plot_style=plot_style
        )
        return fig, fig_zoom
    
    return fig


def combined_normalized_bar_plot_with_reference(
    x_data_dict: List[str],
    y_data_dict: Dict[str, Dict[str, np.ndarray]],
    sample_colors: Dict[str, str],
    xlabel: str,
    ylabel: str,
    title: str,
    figsize: Tuple[int, int],
    log_scale: bool = False,
    plot_style: Optional[Dict[str, Any]] = None,
    add_reference_plot: bool = False,
    reference_y_data_dict: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    reference_xlabel: str = 'Actual Value',
    y_std_data_dict: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    category_label_map: Optional[Dict[str, str]] = None,
) -> plt.Figure:
    """
    Create grouped bar plot with optional reference panel.
    
    Main plot shows grouped bars for multiple Y values at each X position.
    Optional reference panel shows actual (non-normalized) values as grouped horizontal bars.
    
    Parameters
    ----------
    x_data_dict : list of str or dict
        Either a list of string labels for X positions (e.g., ['0%', '20%', '40%']),
        or a dictionary {sample_name: x_array} with X positions for each sample.
        If list, all samples share the same labels.
        If dict, all samples should have the same X positions for grouping.
    y_data_dict : dict
        Dictionary {sample_name: {category_name: y_array}} with Y data.
        Each sample can have multiple categories (bars) per X position.
        Example: {'W6_100': {'loading': array([...]), 'unloading': array([...])}}
    y_std_data_dict : dict, optional
        Dictionary {sample_name: {category_name: std_array}} matching y_data_dict.
        When provided, error bars are drawn per bar.
    sample_colors : dict
        Dictionary {sample_name: color} for sample identification
    xlabel : str
        Label for X-axis
    ylabel : str
        Label for Y-axis
    title : str
        Plot title
    figsize : tuple
        Figure size (width, height)
    log_scale : bool
        If True, use logarithmic Y-axis scale
    plot_style : dict, optional
        Plot styling configuration. If None, uses defaults.
    add_reference_plot : bool
        If True, add reference panel on the right
    reference_y_data_dict : dict, optional
        Y data for reference plot (similar to y_data_dict)
    reference_xlabel : str, optional
        Label for X-axis of reference plot (default: 'Actual Value')
    category_label_map : dict, optional
        Optional mapping from category keys in y_data_dict to display names
        used in the hatch-pattern legend (e.g., {'ours': 'Ours', 'calc': 'Calculated'}).
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
        
    Examples
    --------
    >>> # Case 1: Using string labels
    >>> x_labels = ['0%', '20%', '40%', '60%', '80%', '100%']
    >>> y_data = {
    ...     'Sample1': {'SEA': np.array([0, 2, 4, 6, 8, 10])},
    ...     'Sample2': {'SEA': np.array([0, 3, 6, 9, 12, 15])}
    ... }
    >>> colors = {'Sample1': '#FF0000', 'Sample2': '#0000FF'}
    >>> fig = combined_normalized_bar_plot_with_reference(
    ...     x_labels, y_data, colors, 'Strain', 'SEA', 'Title', (12, 6)
    ... )
    
    >>> # Case 2: Using numeric x positions
    >>> x_data = {
    ...     'Sample1': np.array([0, 1, 2]),
    ...     'Sample2': np.array([0, 1, 2])
    ... }
    >>> y_data = {
    ...     'Sample1': {
    ...         'Loading': np.array([10, 20, 30]),
    ...         'Unloading': np.array([8, 18, 28])
    ...     },
    ...     'Sample2': {
    ...         'Loading': np.array([12, 22, 32]),
    ...         'Unloading': np.array([10, 20, 30])
    ...     }
    ... }
    >>> colors = {'Sample1': '#FF0000', 'Sample2': '#0000FF'}
    >>> fig = combined_normalized_bar_plot_with_reference(
    ...     x_data, y_data, colors, 'X', 'Y', 'Title', (12, 6)
    ... )
    
    Notes
    -----
    - When using numeric X values, they are normalized to [0, 1] in the main plot
    - When using string labels, they are evenly spaced
    - Bars are grouped by X position, with samples side-by-side
    - Each sample can have multiple categories (different bar patterns)
    - Reference plot shows actual (non-normalized) values
    """
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 9
        }
    
    # Create figure with GridSpec
    if add_reference_plot:
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(1, 20, wspace=0.3)
        ax_main = fig.add_subplot(gs[0, :17])
        ax_ref = fig.add_subplot(gs[0, 18:])
    else:
        fig, ax_main = plt.subplots(figsize=figsize)
    
    # Handle x_data_dict - can be either list of strings or dict of arrays
    if isinstance(x_data_dict, list):
        # String labels: create evenly spaced numeric positions
        x_labels = x_data_dict
        n_x_positions = len(x_labels)
        x_positions = np.arange(n_x_positions)
        x_norm = x_positions  # No normalization needed, already 0, 1, 2, ...
        use_string_labels = True
    else:
        # Dictionary of arrays: use numeric positions
        first_sample = list(x_data_dict.keys())[0]
        x_positions = x_data_dict[first_sample]
        n_x_positions = len(x_positions)
        
        # Normalize X positions to [0, 1]
        max_x = max([np.max(x) for x in x_data_dict.values()])
        x_norm = x_positions / max_x
        x_labels = None
        use_string_labels = False
    
    # Get all unique categories across all samples
    all_categories = set()
    for sample_data in y_data_dict.values():
        all_categories.update(sample_data.keys())
    categories = sorted(list(all_categories))
    n_categories = len(categories)
    
    # Prepare for grouped bars
    sample_names = list(sample_colors.keys())
    n_samples = len(sample_names)
    
    # Bar width and spacing
    total_width = 0.8  # Total width for all bars at one X position
    bar_width = total_width / (n_samples * n_categories)
    group_width = bar_width * n_categories
    
    # Hatching patterns for categories
    patterns = ['', '///', '\\\\\\', '|||', '---', '+++', 'xxx', 'ooo', 'OOO', '...']
    category_patterns = {cat: patterns[i % len(patterns)] for i, cat in enumerate(categories)}
    
    # Plot bars
    #
    # IMPORTANT: Center bars per X label based on available data.
    # If some samples/categories are missing (or NaN) at a given X position,
    # the remaining bars are centered on that label.
    sample_labeled: set[str] = set()
    for x_idx in range(n_x_positions):
        bars_at_x: List[Tuple[str, str, float, Optional[float]]] = []

        for sample_name in sample_names:
            if sample_name not in y_data_dict:
                continue
            sample_y_data = y_data_dict[sample_name]

            for category in categories:
                if category not in sample_y_data:
                    continue

                y_values = sample_y_data[category]
                if x_idx >= len(y_values):
                    continue

                y_val = float(y_values[x_idx])
                if not np.isfinite(y_val):
                    continue

                y_std_val: Optional[float] = None
                if y_std_data_dict is not None:
                    sample_std_data = y_std_data_dict.get(sample_name, {})
                    if category in sample_std_data:
                        std_arr = sample_std_data[category]
                        if x_idx < len(std_arr):
                            std_candidate = float(std_arr[x_idx])
                            y_std_val = std_candidate if np.isfinite(std_candidate) else None

                bars_at_x.append((sample_name, category, y_val, y_std_val))

        k = len(bars_at_x)
        if k == 0:
            continue

        # Center group around the X tick
        x_center = float(x_norm[x_idx])
        total_group_width = k * bar_width
        start = x_center - (total_group_width / 2.0) + (bar_width / 2.0)
        x_positions_bar = start + (np.arange(k) * bar_width)

        for i, (sample_name, category, y_val, y_std_val) in enumerate(bars_at_x):
            color = sample_colors.get(sample_name, 'C0')
            label = sample_name if sample_name not in sample_labeled else '_nolegend_'
            sample_labeled.add(sample_name)

            ax_main.bar(
                x_positions_bar[i],
                y_val,
                width=bar_width,
                color=color,
                edgecolor='black',
                linewidth=1,
                hatch=category_patterns[category],
                yerr=y_std_val,
                capsize=3 if y_std_val is not None else 0,
                label=label,
            )
    
    # Main plot formatting
    ax_main.set_xlabel(xlabel, fontsize=plot_style['label_size'], 
                      fontfamily=plot_style['font_family'])
    ax_main.set_ylabel(ylabel + (' (log scale)' if log_scale else ''), 
                      fontsize=plot_style['label_size'], 
                      fontfamily=plot_style['font_family'])
    ax_main.set_title(title + (' (Log Scale)' if log_scale else ''), 
                     fontsize=plot_style['title_size'], 
                     fontfamily=plot_style['font_family'])
    
    # Set X-axis formatting based on data type
    if use_string_labels:
        # Use string labels at integer positions
        ax_main.set_xticks(x_norm)
        ax_main.set_xticklabels(x_labels, fontsize=plot_style['tick_size'])
        ax_main.set_xlim(-0.5, n_x_positions - 0.5)
    else:
        # Use normalized positions
        ax_main.set_xlim(-0.1, 1.1)
    
    ax_main.tick_params(axis='both', labelsize=plot_style['tick_size'])
    ax_main.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Create custom legend:
    # - Sample legend encodes color
    # - Category legend encodes hatch pattern (only when multiple categories exist)
    handles, labels = ax_main.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))

    sample_handles: List[Any] = []
    sample_labels: List[str] = []
    for sample_name in sample_names:
        if sample_name in by_label:
            sample_handles.append(by_label[sample_name])
            sample_labels.append(sample_name)

    category_handles: List[Any] = []
    category_labels: List[str] = []
    if n_categories > 1:
        for category in categories:
            display = category_label_map.get(category, category) if category_label_map else category
            category_handles.append(
                patches.Patch(
                    facecolor='white',
                    edgecolor='black',
                    hatch=category_patterns[category],
                    label=display,
                )
            )
            category_labels.append(display)

    ax_main.legend(
        sample_handles + category_handles,
        sample_labels + category_labels,
        loc='best',
        fontsize=plot_style['legend_size'],
        framealpha=0.9,
    )
    
    if log_scale:
        ax_main.set_yscale('log')
    
    # Reference plot (if requested)
    if add_reference_plot and reference_y_data_dict is not None:
        # Extract categories from reference data (may be different from main plot)
        ref_categories = set()
        for sample_data in reference_y_data_dict.values():
            ref_categories.update(sample_data.keys())
        ref_categories = sorted(list(ref_categories))
        
        _create_reference_grouped_bars(
            ax_ref, reference_y_data_dict, sample_colors, 
            ref_categories, category_patterns, plot_style,
            x_labels if use_string_labels else None,
            reference_xlabel
        )
    
    try:
        plt.tight_layout()
    except:
        pass  # Ignore tight_layout errors with complex subplot layouts
    return fig


def stacked_bar_plot_with_components(
    x_labels: List[str],
    y_data_dict: Dict[str, Dict[str, np.ndarray]],
    *,
    sample_colors: Dict[str, str],
    components_order: List[str],
    xlabel: str,
    ylabel: str,
    title: str,
    figsize: Tuple[int, int],
    plot_style: Optional[Dict[str, Any]] = None,
    component_label_map: Optional[Dict[str, str]] = None,
    component_hatches: Optional[Dict[str, str]] = None,
) -> plt.Figure:
    """Stacked bar plot: stacks multiple components per sample at each X label.

    Intended for showing additive contributions (e.g., U_peak + U_post-peak).
    The legend encodes:
    - sample (color)
    - component (hatch)
    """
    if plot_style is None:
        plot_style = get_default_plot_style()

    fig, ax = plt.subplots(figsize=figsize)

    x_positions = np.arange(len(x_labels), dtype=float)
    n_x = len(x_labels)
    sample_names = list(sample_colors.keys())
    if not sample_names:
        return fig

    total_width = 0.8
    bar_width = total_width / max(1, len(sample_names))

    if component_hatches is None:
        patterns = ['', '///', '\\\\', '|||', '---', '+++', 'xxx', 'ooo', 'OOO', '...']
        component_hatches = {c: patterns[i % len(patterns)] for i, c in enumerate(components_order)}

    sample_labeled: set[str] = set()
    for x_idx in range(n_x):
        stacks_at_x: List[str] = []
        for sample_name in sample_names:
            sample_components = y_data_dict.get(sample_name, {})
            vals = []
            for comp in components_order:
                arr = sample_components.get(comp)
                if arr is None or x_idx >= len(arr):
                    vals.append(np.nan)
                else:
                    vals.append(float(arr[x_idx]))
            total = np.nansum(vals)
            if np.isfinite(total) and total != 0.0:
                stacks_at_x.append(sample_name)

        k = len(stacks_at_x)
        if k == 0:
            continue

        x_center = float(x_positions[x_idx])
        total_group_width = k * bar_width
        start = x_center - (total_group_width / 2.0) + (bar_width / 2.0)
        x_pos_bars = start + (np.arange(k) * bar_width)

        for i, sample_name in enumerate(stacks_at_x):
            color = sample_colors.get(sample_name, 'C0')
            sample_components = y_data_dict.get(sample_name, {})

            bottom = 0.0
            for comp in components_order:
                arr = sample_components.get(comp)
                if arr is None or x_idx >= len(arr):
                    continue
                val = float(arr[x_idx])
                if not np.isfinite(val) or val == 0.0:
                    continue

                label = sample_name if sample_name not in sample_labeled else '_nolegend_'
                ax.bar(
                    x_pos_bars[i],
                    val,
                    width=bar_width,
                    bottom=bottom,
                    color=color,
                    edgecolor='black',
                    linewidth=1,
                    hatch=component_hatches.get(comp, ''),
                    label=label,
                )
                sample_labeled.add(sample_name)
                bottom += val

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=plot_style['tick_size'])
    ax.set_xlabel(xlabel, fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_ylabel(ylabel, fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax.set_title(title, fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', labelsize=plot_style['tick_size'])

    # Legend: sample colors + component hatches
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    sample_handles = [by_label[s] for s in sample_names if s in by_label]
    sample_labels = [s for s in sample_names if s in by_label]

    component_handles: List[Any] = []
    component_labels: List[str] = []
    for comp in components_order:
        disp = component_label_map.get(comp, comp) if component_label_map else comp
        component_handles.append(
            patches.Patch(facecolor='white', edgecolor='black', hatch=component_hatches.get(comp, ''), label=disp)
        )
        component_labels.append(disp)

    ax.legend(
        sample_handles + component_handles,
        sample_labels + component_labels,
        loc='best',
        fontsize=plot_style['legend_size'],
        framealpha=0.9,
    )

    try:
        plt.tight_layout()
    except Exception:
        pass
    return fig


def _create_reference_grouped_bars(
    ax: plt.Axes,
    y_data_dict: Dict[str, Dict[str, np.ndarray]],
    sample_colors: Dict[str, str],
    categories: List[str],
    category_patterns: Dict[str, str],
    plot_style: Dict[str, Any],
    x_labels: Optional[List[str]] = None,
    reference_xlabel: str = 'Actual Value'
):
    """
    Create grouped horizontal bar plot for reference panel.
    
    Shows values for each X label position, with bars grouped by sample.
    Internal helper function for combined_normalized_bar_plot_with_reference.
    
    The reference plot shows horizontal bars where:
    - Y-axis has one position per X label (e.g., "0%", "20%", etc.)
    - For each Y position, there are multiple bars (one per sample)
    - Each bar shows the actual reference value for that sample at that X position
    """
    sample_names = list(sample_colors.keys())
    n_samples = len(sample_names)
    
    # Get number of X positions from first sample's first category
    first_sample = list(y_data_dict.keys())[0]
    first_category = categories[0]
    n_x_positions = len(y_data_dict[first_sample][first_category])
    
    # Bar height and spacing
    total_height = 0.8
    bar_height = total_height / n_samples
    
    # Y positions for each X label
    y_positions = np.arange(n_x_positions)
    
    # Collect all values to determine max for threshold calculation
    all_values = []
    for sample_name in sample_names:
        if sample_name in y_data_dict:
            for category in categories:
                if category in y_data_dict[sample_name]:
                    all_values.extend(y_data_dict[sample_name][category])
    
    max_value = max(all_values) if all_values else 1.0
    
    # Plot grouped bars for each X position
    for x_idx in range(n_x_positions):
        for s_idx, sample_name in enumerate(sample_names):
            if sample_name not in y_data_dict:
                continue
            
            color = sample_colors[sample_name]
            sample_y_data = y_data_dict[sample_name]
            
            # For each category, get value at this X position
            # (typically there's only one category in reference, e.g., 'Strain')
            for category in categories:
                if category not in sample_y_data:
                    continue
                
                values = sample_y_data[category]
                if x_idx >= len(values):
                    continue
                    
                value = values[x_idx]
                
                # Calculate y position for this specific bar
                offset = (s_idx * bar_height) - (total_height / 2)
                y_pos = y_positions[x_idx] + offset
                
                # Plot horizontal bar
                ax.barh(
                    y_pos,
                    value,
                    height=bar_height * 0.9,  # Small gap between bars
                    color=color,
                    edgecolor='black',
                    linewidth=1
                )
                
                # Add value label - position depends on bar size
                if value > 0:
                    # Determine label position and styling based on bar value
                    if value >= 0.5*max_value:
                        # Large bar: label inside, centered, white
                        label_x = value * 0.5
                        label_ha = 'center'
                        label_color = 'black'
                    else:
                        # Small bar: label outside to the right, black
                        label_x = value + (max_value * 0.1)  # Small offset from bar end
                        label_ha = 'left'
                        label_color = 'black'
                    
                    ax.text(
                        label_x, y_pos, f'{value:.3f}',
                        va='center', ha=label_ha,
                        fontsize=plot_style['tick_size'] - 2,
                        fontfamily=plot_style['font_family'],
                        rotation=0,
                        color=label_color,
                        weight='bold'
                    )
    
    # Configure reference axis
    ax.set_yticks(y_positions)
    if x_labels is not None:
        ax.set_yticklabels(x_labels, fontsize=plot_style['tick_size'],
                          fontfamily=plot_style['font_family'])
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.set_xlabel(reference_xlabel, fontsize=plot_style['label_size'],
                  fontfamily=plot_style['font_family'])
    ax.set_title('Reference', fontsize=plot_style['title_size'],
                fontfamily=plot_style['font_family'])
    ax.invert_yaxis()
    ax.tick_params(axis='both', labelsize=plot_style['tick_size'])
    ax.grid(axis='x', alpha=0.3, linestyle='--')


def plot_traffic_light_regime_bars(
    regime_boundaries_dict: Dict[str, Dict[str, float]],
    sample_colors: Dict[str, str],
    max_values: Dict[str, float],
    orientation: str = 'horizontal',
    output_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 8),
    plot_name: str = 'Three-Regime Progression',
    regime_names: Optional[Dict[str, str]] = None,
    plot_style: Optional[Dict[str, Any]] = None,
    xlabel: str = 'Normalized Value (0 = Start, 1 = Max)'
) -> plt.Figure:
    """
    Create traffic light regime visualization with pastel colors (general-purpose).
    
    Shows three regimes using a traffic light colormap (green -> yellow -> red)
    for each sample, with normalized values on one axis and a reference showing
    actual max values.
    
    Parameters
    ----------
    regime_boundaries_dict : dict
        Dictionary {sample_name: {'regime1_end': float, 'regime2_end': float, 'max': float}}
        All values in actual units (will be normalized internally).
        Keys should be: first boundary, second boundary, and 'max' for the total.
    sample_colors : dict
        Dictionary {sample_name: color} for sample identification
    max_values : dict
        Dictionary {sample_name: max_value} for reference panel
    orientation : str
        'horizontal' or 'vertical' - controls bar orientation
    output_path : Path, optional
        Path to save plot
    figsize : tuple
        Figure size
    plot_name : str
        Name/title of the plot (default: 'Three-Regime Progression')
    regime_names : dict, optional
        Dictionary with keys 'regime1', 'regime2', 'regime3' to define regime labels
        (default: {'regime1': 'Regime 1', 'regime2': 'Regime 2', 'regime3': 'Regime 3'})
    plot_style : dict, optional
        Plot styling configuration. If None, uses defaults.
        Keys: 'font_family', 'title_size', 'label_size', 'tick_size', 'legend_size'
    xlabel : str
        Label for the x-axis (default: 'Normalized Value (0 = Start, 1 = Max)')
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
        
    Notes
    -----
    - Green zone: 0 to first boundary (regime 1)
    - Yellow zone: first boundary to second boundary (regime 2)
    - Red zone: second boundary to max (regime 3)
    
    This is a general-purpose function that can be used for any three-regime
    visualization, not just mechanical strain regimes.
    """
    # Set default regime names if not provided
    if regime_names is None:
        regime_names = {
            'regime1': 'Regime 1',
            'regime2': 'Regime 2',
            'regime3': 'Regime 3'
        }
    
    # Default plot_style if not provided
    if plot_style is None:
        plot_style = {
            'font_family': 'Helvetica',
            'title_size': 14,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 9
        }
    
    # Get traffic light palette
    traffic_palette = get_palette('traffic_light')
    if traffic_palette is None:
        raise ValueError("Traffic light palette not found in palette_database")
    
    # Create custom colormap for regime transitions
    # Green for first regime, yellow for second, red for third
    green_color = traffic_palette.tones[0]  # Pastel green
    yellow_color = traffic_palette.tones[6]  # Pastel yellow
    red_color = traffic_palette.tones[-1]  # Pastel red
    
    # Create figure
    fig = plt.figure(figsize=figsize)
    
    if orientation == 'horizontal':
        gs = fig.add_gridspec(1, 20, wspace=0.3)
        ax_main = fig.add_subplot(gs[0, :17])
        ax_ref = fig.add_subplot(gs[0, 18:])
        _plot_horizontal_traffic_bars(ax_main, ax_ref, regime_boundaries_dict,
                                      sample_colors, max_values,
                                      green_color, yellow_color, red_color,
                                      plot_name, regime_names, plot_style, xlabel)
    else:  # vertical
        gs = fig.add_gridspec(20, 1, hspace=0.3)
        ax_main = fig.add_subplot(gs[:17, 0])
        ax_ref = fig.add_subplot(gs[18:, 0])
        _plot_vertical_traffic_bars(ax_main, ax_ref, regime_boundaries_dict,
                                    sample_colors, max_values,
                                    green_color, yellow_color, red_color,
                                    plot_name, regime_names, plot_style, xlabel)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300)
    
    return fig

def _plot_horizontal_traffic_bars(
    ax_main, ax_ref,
    regime_boundaries_dict: Dict[str, Dict[str, float]],
    sample_colors: Dict[str, str],
    max_values: Dict[str, float],
    green_color: str,
    yellow_color: str,
    red_color: str,
    plot_name: str,
    regime_names: Dict[str, str],
    plot_style: Dict[str, Any],
    xlabel: str
):
    """Internal function for horizontal traffic light bars (general-purpose)."""
    # Use sample_colors keys to maintain order from representative_color_mapping
    sample_names = list(sample_colors.keys())
    y_pos = np.arange(len(sample_names))
    
    for i, sample_name in enumerate(sample_names):
        boundaries = regime_boundaries_dict[sample_name]
        
        # Get boundary values - flexible key names
        # Try to get keys, fallback to first two keys in dict
        keys = list(boundaries.keys())
        keys = [k for k in keys if k != 'max']  # Remove 'max' from boundaries
        
        if len(keys) < 2:
            raise ValueError(f"Need at least 2 boundary values (got {len(keys)})")
        
        boundary1 = boundaries[keys[0]]
        boundary2 = boundaries[keys[1]]
        max_val = boundaries.get('max', max_values.get(sample_name, boundary2))
        
        # Normalize to [0, 1]
        norm_boundary1 = boundary1 / max_val
        norm_boundary2 = boundary2 / max_val
        
        # Green zone: 0 to first boundary
        ax_main.barh(i, norm_boundary1, left=0, height=0.8,
                    color=green_color, edgecolor='black', linewidth=0.5)
        
        # Yellow zone: first boundary to second boundary
        ax_main.barh(i, norm_boundary2 - norm_boundary1, left=norm_boundary1, height=0.8,
                    color=yellow_color, edgecolor='black', linewidth=0.5)
        
        # Red zone: second boundary to max
        ax_main.barh(i, 1.0 - norm_boundary2, left=norm_boundary2, height=0.8,
                    color=red_color, edgecolor='black', linewidth=0.5)
    
    ax_main.set_yticks(y_pos)
    ax_main.set_yticklabels(sample_names, fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
    ax_main.set_xlabel(xlabel, fontsize=plot_style['label_size'], 
                       fontfamily=plot_style['font_family'])
    ax_main.set_ylabel('Sample', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax_main.set_title(plot_name, fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax_main.invert_yaxis()
    ax_main.grid(axis='x', alpha=0.3)
    ax_main.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    # Legend with custom regime names
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=green_color, edgecolor='black', label=regime_names['regime1']),
        Patch(facecolor=yellow_color, edgecolor='black', label=regime_names['regime2']),
        Patch(facecolor=red_color, edgecolor='black', label=regime_names['regime3'])
    ]
    ax_main.legend(handles=legend_elements, loc='upper right', fontsize=plot_style['legend_size'])
    
    # Reference panel showing actual max values - RIGHT TO LEFT bars
    # Maintain order from sample_colors (representative_color_mapping)
    ref_y_pos = np.arange(len(sample_names))
    
    for i, sample_name in enumerate(sample_names):
        max_val = max_values[sample_name]
        color = sample_colors[sample_name]
        
        # Plot bars from right to left
        ax_ref.barh(i, -max_val, color=color, edgecolor='black', linewidth=1)
        
        # Add text label inside the bar, vertically oriented
        ax_ref.text(-max_val*0.98, i, f'{max_val:.3f}', 
                   ha='right', va='center', fontsize=plot_style['tick_size'], 
                   fontfamily=plot_style['font_family'], rotation=90)
    
    # Configure reference axis
    ax_ref.set_yticks(ref_y_pos)
    ax_ref.set_yticklabels(sample_names, fontsize=plot_style['tick_size'], 
                           fontfamily=plot_style['font_family'])
    ax_ref.yaxis.tick_right()
    ax_ref.yaxis.set_label_position('right')
    ax_ref.set_xlabel('Max Value', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax_ref.set_title('Range', fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax_ref.invert_yaxis()
    ax_ref.invert_xaxis()  # Invert X to make bars go right to left
    ax_ref.set_xticks([0, -0.5*max(max_values.values()), -max(max_values.values())])
    ax_ref.set_xticklabels(['0', f'{0.5*max(max_values.values()):.2f}', f'{max(max_values.values()):.2f}'],
                           fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
    ax_ref.tick_params(axis='both', labelsize=plot_style['tick_size'])
    ax_ref.grid(axis='x', alpha=0.3)


def _plot_vertical_traffic_bars(
    ax_main, ax_ref,
    regime_boundaries_dict: Dict[str, Dict[str, float]],
    sample_colors: Dict[str, str],
    max_values: Dict[str, float],
    green_color: str,
    yellow_color: str,
    red_color: str,
    plot_name: str,
    regime_names: Dict[str, str],
    plot_style: Dict[str, Any],
    xlabel: str
):
    """Internal function for vertical traffic light bars (general-purpose)."""
    # Use sample_colors keys to maintain order from representative_color_mapping
    sample_names = list(sample_colors.keys())
    x_pos = np.arange(len(sample_names))
    
    for i, sample_name in enumerate(sample_names):
        boundaries = regime_boundaries_dict[sample_name]
        
        # Get boundary values - flexible key names
        keys = list(boundaries.keys())
        keys = [k for k in keys if k != 'max']  # Remove 'max' from boundaries
        
        if len(keys) < 2:
            raise ValueError(f"Need at least 2 boundary values (got {len(keys)})")
        
        boundary1 = boundaries[keys[0]]
        boundary2 = boundaries[keys[1]]
        max_val = boundaries.get('max', max_values.get(sample_name, boundary2))
        
        # Normalize to [0, 1]
        norm_boundary1 = boundary1 / max_val
        norm_boundary2 = boundary2 / max_val
        
        # Green zone: 0 to first boundary
        ax_main.bar(i, norm_boundary1, bottom=0, width=0.8,
                   color=green_color, edgecolor='black', linewidth=0.5)
        
        # Yellow zone: first boundary to second boundary
        ax_main.bar(i, norm_boundary2 - norm_boundary1, bottom=norm_boundary1, width=0.8,
                   color=yellow_color, edgecolor='black', linewidth=0.5)
        
        # Red zone: second boundary to max
        ax_main.bar(i, 1.0 - norm_boundary2, bottom=norm_boundary2, width=0.8,
                   color=red_color, edgecolor='black', linewidth=0.5)
        
        # Add sample label at the end of the bar (top)
        ax_main.text(i, 1.0, f'{sample_name}', ha='center', va='bottom',
                    fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'], rotation=90)
    
    ax_main.set_xticks(x_pos)
    ax_main.set_xticklabels(sample_names, rotation=45, ha='right', fontsize=plot_style['tick_size'], 
                            fontfamily=plot_style['font_family'])
    ax_main.set_ylabel(xlabel, fontsize=plot_style['label_size'], 
                       fontfamily=plot_style['font_family'])
    ax_main.set_xlabel('Sample', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax_main.set_title(plot_name, fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax_main.set_ylim(0, 1.1)  # Extended to accommodate labels
    ax_main.grid(axis='y', alpha=0.3)
    ax_main.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    # Legend with custom regime names
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=green_color, edgecolor='black', label=regime_names['regime1']),
        Patch(facecolor=yellow_color, edgecolor='black', label=regime_names['regime2']),
        Patch(facecolor=red_color, edgecolor='black', label=regime_names['regime3'])
    ]
    ax_main.legend(handles=legend_elements, loc='upper left', fontsize=plot_style['legend_size'])
    
    # Reference panel showing actual max values
    sorted_samples = sorted(max_values.items(), key=lambda x: x[1])
    ref_x_pos = np.arange(len(sorted_samples))
    
    for i, (sample_name, max_val) in enumerate(sorted_samples):
        color = sample_colors.get(sample_name, '#888888')
        ax_ref.bar(i, max_val, color=color, edgecolor='black', linewidth=1)
        ax_ref.text(i, max_val, f'{max_val:.3f}', ha='center', va='bottom', 
                   fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
    
    ax_ref.set_xticks(ref_x_pos)
    ax_ref.set_xticklabels([name for name, _ in sorted_samples], rotation=45, ha='right', 
                           fontsize=plot_style['tick_size'], fontfamily=plot_style['font_family'])
    ax_ref.set_ylabel('Max Value', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
    ax_ref.set_title('Actual Range Comparison', fontsize=plot_style['title_size'], fontfamily=plot_style['font_family'])
    ax_ref.tick_params(axis='both', labelsize=plot_style['tick_size'])
    ax_ref.grid(axis='y', alpha=0.3)


def _get_default_markers(sample_types: List[str]) -> Dict[str, str]:
    """
    Generate default marker shapes for sample types.
    
    Parameters
    ----------
    sample_types : List[str]
        List of sample type names
        
    Returns
    -------
    Dict[str, str]
        Mapping of sample type to marker shape
    """
    marker_shapes = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    markers = {}
    for i, sample_type in enumerate(sample_types):
        markers[sample_type] = marker_shapes[i % len(marker_shapes)]
    return markers


def create_comparative_XY_plot(
    trajectory_data: Dict,
    sample_colors: Dict[str, str],
    plot_style: Dict,
    x_data_func,
    y_data_func,
    title: str = 'Trajectory Plot',
    x_label: str = 'X Axis',
    y_label: str = 'Y Axis',
    log_x: bool = False,
    log_y: bool = False,
    connect_points: bool = True,
    markers: Dict[str, str] = None,
    marker_labels: Dict[str, str] = None,
    marker_size: int = 200,
    filter_func=None,
    figsize: Tuple[int, int] = (12, 9),
    state_markers: Dict[str, str] = None,
    y_std_func=None,
    create_zoom: bool = False,
    zoom_max_x: Optional[float] = None,
    zoom_max_y: Optional[float] = None,
    zoom_min_x: float = 0,
    zoom_min_y: float = 0
) -> Union[plt.Figure, Tuple[plt.Figure, plt.Figure]]:
    """
    Create comparative XY trajectory plots for multi-sample data.
    
    This is a generalized plotting function that creates scatter plots with optional
    trajectory lines connecting points. It supports custom data extraction functions,
    state-based or sample-based marker shapes, dual legends, and filtering.
    
    The caller should add any reference/margin lines to the returned figure.
    
    Parameters
    ----------
    trajectory_data : Dict
        Dictionary containing trajectory data for all samples
    sample_colors : Dict[str, str]
        Color mapping for sample types
    plot_style : Dict
        Plot styling configuration with keys: 'font_family', 'title_size',
        'label_size', 'tick_size', 'legend_size'
    x_data_func : callable or dict or array-like
        Either a function to extract X data: (sample_data, fabrication_type, palette, default_color) 
        -> List[(x_val, color)] or List[(x_val, color, state)]
        Or a dict mapping sample_type to array of x values, or a single array for all samples
    y_data_func : callable or dict or array-like
        Either a function to extract Y data: (sample_data, fabrication_type, palette, default_color) 
        -> List[(y_val, color)] or List[(y_val, color, state)]
        Or a dict mapping sample_type to array of y values, or a single array for all samples
    title : str
        Plot title
    x_label : str
        X-axis label
    y_label : str
        Y-axis label
    log_x : bool
        Use log scale for X-axis
    log_y : bool
        Use log scale for Y-axis
    connect_points : bool
        Connect points with dashed lines
    markers : Dict[str, str], optional
        Marker shape for each sample type. If None, uses default shapes.
        Example: {'W6_100': 'o', 'AW6-2x2_100': 's', 'AL6-4x4': '^'}
    marker_labels : Dict[str, str], optional
        Labels for markers in second legend. Keys should match state_markers keys.
    marker_size : int
        Size of markers
    filter_func : callable, optional
        Function to filter samples: (sample_type, sample_data) -> bool
    figsize : Tuple[int, int]
        Figure size
    state_markers : Dict[str, str], optional
        Marker shape for each state. When provided, overrides per-sample markers.
        Example: {'effective': 'o', 'plateau': 's', 'densification': 'D'}
    y_std_func : callable or dict or array-like, optional
        Either a function to extract Y standard deviation data: (sample_data, fabrication_type, palette, default_color) 
        -> List[std_val]
        Or a dict mapping sample_type to array of std values, or a single array for all samples.
        If None, no error bars are plotted. Default is None.
    create_zoom : bool, optional
        If True, creates a separate zoom figure. Default is False.
    zoom_max_x : float, optional
        Maximum X value for zoom region. Required if create_zoom is True.
    zoom_max_y : float, optional
        Maximum Y value for zoom region. Required if create_zoom is True.
    zoom_min_x : float, optional
        Minimum X value for zoom region. Default is 0.
    zoom_min_y : float, optional
        Minimum Y value for zoom region. Default is 0.
        
    Returns
    -------
    fig : matplotlib.figure.Figure or Tuple[Figure, Figure]
        If create_zoom is False: returns just the main matplotlib figure
        If create_zoom is True: returns tuple (main_figure, zoom_figure).
        Caller should add any reference lines, save, and close it.
        
    Examples
    --------
    >>> fig = create_comparative_trajectory_plot(
    ...     trajectory_data=data,
    ...     sample_colors=colors,
    ...     plot_style=style,
    ...     x_data_func=extract_x,
    ...     y_data_func=extract_y,
    ...     title='My Plot',
    ...     x_label='X', y_label='Y'
    ... )
    >>> # Add reference lines
    >>> ax = fig.axes[0]
    >>> ax.plot([0, 1], [0, 1], 'k--', label='Reference')
    >>> fig.savefig('plot.png')
    >>> plt.close(fig)
    """
    import matplotlib.patches as mpatches
    
    fig, ax = plt.subplots(figsize=plot_style.get('figsize', figsize))
    
    # Generate default markers if not provided
    if markers is None and state_markers is None:
        markers = _get_default_markers(list(trajectory_data.keys()))
    
    for sample_type, data in trajectory_data.items():
        if sample_type not in sample_colors:
            continue
        
        # Apply filter if provided
        if filter_func and not filter_func(sample_type, data):
            continue
        
        # Get palette for this sample
        palette = get_palette(sample_type)
        rep_color = get_palette_representative_color(sample_type) if palette else sample_colors[sample_type]
        
        fabrication_type = data.get('fabrication_type', 'unknown')
        
        # Extract X and Y data - handle both callable and array-like inputs
        if callable(x_data_func):
            x_points = x_data_func(data, fabrication_type, palette, sample_colors[sample_type])
        elif isinstance(x_data_func, dict):
            # Dict mapping sample_type to x values
            x_vals = x_data_func.get(sample_type, [])
            x_points = [(x, rep_color) for x in x_vals] if x_vals is not None else []
        else:
            # Assume it's array-like (numpy array, list) - use for all samples
            x_points = [(x, rep_color) for x in x_data_func] if x_data_func is not None else []
        
        if callable(y_data_func):
            y_points = y_data_func(data, fabrication_type, palette, sample_colors[sample_type])
        elif isinstance(y_data_func, dict):
            # Dict mapping sample_type to y values
            y_vals = y_data_func.get(sample_type, [])
            y_points = [(y, rep_color) for y in y_vals] if y_vals is not None else []
        else:
            # Assume it's array-like (numpy array, list) - use for all samples
            y_points = [(y, rep_color) for y in y_data_func] if y_data_func is not None else []
        
        # Extract Y standard deviation if function is provided
        y_std_values = None
        if y_std_func is not None:
            if callable(y_std_func):
                y_std_values = y_std_func(data, fabrication_type, palette, sample_colors[sample_type])
            elif isinstance(y_std_func, dict):
                # Dict mapping sample_type to std values
                y_std_values = y_std_func.get(sample_type, None)
            else:
                # Assume it's array-like (numpy array, list) - use for all samples
                y_std_values = y_std_func
        
        # Ensure we have matching data points
        if not x_points or not y_points or len(x_points) != len(y_points):
            continue
        
        # Check if points include state information (3-tuple vs 2-tuple)
        has_state_info = len(x_points[0]) == 3 if x_points else False
        
        if has_state_info:
            x_values = [xp[0] for xp in x_points]
            y_values = [yp[0] for yp in y_points]
            colors = [xp[1] for xp in x_points]
            states = [xp[2] for xp in x_points]  # Extract state identifiers
        else:
            x_values = [xp[0] for xp in x_points]
            y_values = [yp[0] for yp in y_points]
            colors = [xp[1] for xp in x_points]
            states = [None] * len(x_points)
        
        if len(x_values) < 1:
            continue
        
        # Plot connecting line if requested and multiple points
        if connect_points and len(x_values) >= 2:
            ax.plot(x_values, y_values, '--', color=rep_color, linewidth=2, alpha=0.6)
        
        # Plot error bars if std values are provided
        if y_std_values is not None and len(y_std_values) == len(y_values):
            ax.errorbar(x_values, y_values, yerr=y_std_values, fmt='none', 
                       ecolor=rep_color, alpha=0.5, capsize=5, capthick=2, zorder=2)
        
        # Plot points
        for i, (x, y, c, state) in enumerate(zip(x_values, y_values, colors, states)):
            # Determine marker shape
            if state_markers and state:
                marker = state_markers.get(state, 's')
            else:
                marker = markers.get(sample_type, 's') if markers else 's'
            
            ax.scatter(x, y, s=marker_size, marker=marker, c=c, edgecolors='black',
                      linewidth=1.5, label=sample_type if i == 0 else '', zorder=3)
    
    # Formatting
    ax.set_xlabel(x_label + (' (log scale)' if log_x else ''), 
                 fontsize=plot_style['label_size'], 
                 fontfamily=plot_style['font_family'])
    ax.set_ylabel(y_label + (' (log scale)' if log_y else ''),
                 fontsize=plot_style['label_size'],
                 fontfamily=plot_style['font_family'])
    ax.set_title(title, fontsize=plot_style['title_size'], 
                fontfamily=plot_style['font_family'])
    
    if log_x:
        ax.set_xscale('log')
    if log_y:
        ax.set_yscale('log')
    
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Create legend for sample types
    # If there's a second legend (marker_labels), use rectangles for sample types
    # Otherwise, use the actual marker shapes
    if marker_labels is not None:
        # Create primary legend with rectangles when we have a second legend
        primary_legend = ax.legend(fontsize=plot_style['legend_size'], loc='upper left',
                                  handlelength=2, handleheight=1.5, 
                                  labelspacing=0.8, borderpad=1.0,
                                  framealpha=0.9)
        
        # Replace legend handles with rectangles (patches) with black borders
        handles, labels = ax.get_legend_handles_labels()
        rect_handles = []
        for handle in handles:
            # Get the color from the original handle
            if hasattr(handle, 'get_facecolor'):
                color = handle.get_facecolor()
            elif hasattr(handle, 'get_color'):
                color = handle.get_color()
            else:
                color = 'gray'
            # Create a rectangle patch with black border
            rect = mpatches.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black', linewidth=1)
            rect_handles.append(rect)
        
        # Remove the old legend and create new one with rectangle handles
        primary_legend.remove()
        primary_legend = ax.legend(rect_handles, labels, 
                                  fontsize=plot_style['legend_size'], loc='upper left',
                                  handlelength=2, handleheight=1.5, 
                                  labelspacing=0.8, borderpad=1.0,
                                  framealpha=0.9)
        
        # Create custom handles for marker shapes (second legend)
        marker_handles = []
        
        # Use state_markers if available, otherwise fall back to markers
        marker_dict = state_markers if state_markers is not None else markers
        
        for marker_key, marker_label in marker_labels.items():
            marker_shape = marker_dict.get(marker_key, 's') if marker_dict else 's'
            handle = plt.Line2D([0], [0], marker=marker_shape, color='w', 
                              markerfacecolor='gray', markersize=10, 
                              markeredgecolor='black', linewidth=1.5,
                              label=marker_label, linestyle='None')
            marker_handles.append(handle)
        
        # Add the second legend - position it to avoid overlap with primary legend
        ax.add_artist(primary_legend)  # Add first legend as artist to preserve it
        ax.legend(handles=marker_handles, fontsize=plot_style['legend_size'], 
                 loc='lower right', title='Marker Labels',
                 handlelength=2, handleheight=1.5, 
                 labelspacing=0.8, borderpad=1.0,
                 framealpha=0.9)
    else:
        # No second legend - keep original marker shapes in the legend
        ax.legend(fontsize=plot_style['legend_size'], loc='best',
                 handlelength=2, handleheight=1.5, 
                 labelspacing=0.8, borderpad=1.0,
                 framealpha=0.9)
    
    ax.tick_params(axis='both', labelsize=plot_style['tick_size'])
    
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    # Create zoom figure if requested
    if create_zoom and zoom_max_x is not None and zoom_max_y is not None:
        fig_zoom = create_zoom_figure(
            fig, ax, zoom_max_x, zoom_max_y,
            min_x=zoom_min_x, min_y=zoom_min_y,
            xlabel=x_label, ylabel=y_label,
            plot_style=plot_style
        )
        return fig, fig_zoom
    
    return fig


