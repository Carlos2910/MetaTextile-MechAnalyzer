"""Impact Energy Dissipation Metrics.

Implements the metrics defined in "1. Energy Dissipation Metrics" of:
"Impact Analysis Metrics Report: PBAM A.md".

Data model:
- A *sample type* can have multiple *impact energies* (J).
- Each energy can have multiple *replicates* (tests).

Computed per test (using canonical columns):
- $U_{peak}$: energy up to the peak load index.
- $U_{post\text{-}peak}$: additional absorbed energy after peak load (densification/over-travel).
- $U_{abs,total} = U_{peak} + U_{post\text{-}peak}$
- $U_{rec}$: recovered energy (rebound only), from first return-to-zero-force to end-of-test.
- $U_{diss} = U_{abs,total} - U_{rec}$
- $\\eta = U_{diss} / U_{abs}$

Persistence:
- Consolidates all arrays into a single sample_metadata.json property named
    "impact-energy".
"""

from __future__ import annotations

from pathlib import Path
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from metatextile_mechanalyzer.core.json_utils import load_json, save_analysis_results
from metatextile_mechanalyzer.core.sample_metadata import AddSampleMetadataProperty
from metatextile_mechanalyzer.core.sample_metadata import GetSampleTypeRepresentativeColor
from metatextile_mechanalyzer.core.sample_metadata import GetSampleMetadata
from metatextile_mechanalyzer.analysis.utils.config_utils import GetData, GetSampleTypes, get_plot_style
from metatextile_mechanalyzer.analysis.utils.curve_analysis import compute_cumulative_integral
from metatextile_mechanalyzer.analysis.utils.energy_utils import compute_total_energy_from_force_displacement
from metatextile_mechanalyzer.analysis.utils.energy_utils import compute_cumulative_energy_from_force_displacement
from metatextile_mechanalyzer.analysis.utils.impact_utils import (
    ImpactAnchorDetectionParams,
    compute_u_abs_total_j,
    compute_u_rec_j,
    detect_impact_anchors,
    group_impact_data_by_energy,
    resolve_force_stability_band,
)
from metatextile_mechanalyzer.analysis.utils.output_utils import get_analysis_output_folder, save_figure
from metatextile_mechanalyzer.analysis.utils.plot_utils import (
    combined_normalized_bar_plot_with_reference,
    stacked_bar_plot_with_components,
    create_comparative_XY_plot,
)


def _extract_instrument_energy_metrics(
    ecalc: np.ndarray,
    *,
    idx_f_peak: int,
    idx_sep: int,
    idx_for_polarity_check: int,
) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Extract energy metrics from instrument channel "Calculated energy (J)".

    This centralizes:
    - polarity normalization (so loading energy is positive)
    - baseline subtraction
    - derived scalar quantities used in both results and diagnostics

    Returns (e_adj, metrics). If the input is unusable, returns (None, metrics)
    with NaNs.
    """

    metrics: Dict[str, float] = {
        'Ecalc_Fpeak_J': float('nan'),
        'U_peak_calc_J': float('nan'),
        'U_abs_total_calc_J': float('nan'),
        'U_post_peak_calc_J': float('nan'),
        'U_diss_calc_J': float('nan'),
        'U_rec_calc_J': float('nan'),
        'Ecalc_polarity_flipped': 0.0,
    }

    if ecalc is None:
        return None, metrics

    try:
        ecalc_arr = np.asarray(ecalc, dtype=float)
    except Exception:
        return None, metrics

    if ecalc_arr.size == 0:
        return None, metrics

    n = int(ecalc_arr.size)
    idx_f_peak_i = max(0, min(int(idx_f_peak), n - 1))
    idx_sep_i = max(0, min(int(idx_sep), n - 1))
    idx_pol_i = max(0, min(int(idx_for_polarity_check), n - 1))

    # Polarity normalize so absorbed energy during loading is positive.
    loading_max = float(np.nanmax(ecalc_arr[: idx_pol_i + 1]))
    flip = bool(np.isfinite(loading_max) and loading_max < 0)
    e_adj = (-ecalc_arr) if flip else ecalc_arr
    metrics['Ecalc_polarity_flipped'] = float(1.0 if flip else 0.0)

    base = float(e_adj[0]) if np.isfinite(e_adj[0]) else 0.0
    ecalc_f_peak_j = float(e_adj[idx_f_peak_i] - base)
    u_peak_calc = float(e_adj[idx_f_peak_i] - base)
    u_abs_total_calc = float(np.nanmax(e_adj) - base)
    u_post_peak_calc = float(u_abs_total_calc - u_peak_calc)
    if np.isfinite(u_post_peak_calc) and u_post_peak_calc < 0:
        u_post_peak_calc = 0.0

    # Dissipated energy proxy from instrument curve at end-of-test marker.
    u_diss_calc = float(e_adj[idx_sep_i] - base)
    # Recovery is the drop from max absorbed to end value (≈0 for non-rebound).
    u_rec_calc = float(u_abs_total_calc - u_diss_calc)
    if np.isfinite(u_rec_calc) and u_rec_calc < 0:
        u_rec_calc = 0.0

    metrics.update(
        {
            'Ecalc_Fpeak_J': ecalc_f_peak_j,
            'U_peak_calc_J': u_peak_calc,
            'U_abs_total_calc_J': u_abs_total_calc,
            'U_post_peak_calc_J': u_post_peak_calc,
            'U_diss_calc_J': u_diss_calc,
            'U_rec_calc_J': u_rec_calc,
        }
    )
    return e_adj, metrics


def _annotate_bar_values(
    fig: plt.Figure,
    *,
    plot_style: Dict,
    fmt: Optional[str] = None,
    rotation: Optional[int] = None,
) -> None:
    """Add numeric labels to bar plots.

    This is intentionally done as a post-processing step so we don't need to
    change the shared plotting utilities.
    """
    if fig is None or not getattr(fig, 'axes', None):
        return

    ax = fig.axes[0]
    patches = [p for p in getattr(ax, 'patches', []) if hasattr(p, 'get_height')]
    if not patches:
        return

    # If the plot is dense, use a more compact labeling style.
    xticks = getattr(ax, 'get_xticks', lambda: [])()
    n_groups = max(1, len(xticks))
    density = float(len(patches)) / float(n_groups)
    if fmt is None:
        fmt = '{:.2f}'
    if rotation is None:
        rotation = 90 if density > 3.0 else 0

    # Give the figure a bit more vertical room when many labels are expected.
    if len(patches) > 18:
        w, h = fig.get_size_inches()
        scale = 1.18 if len(patches) <= 40 else 1.30
        fig.set_size_inches(float(w), float(h) * scale, forward=True)

    ylim = ax.get_ylim()
    y_min, y_max = float(ylim[0]), float(ylim[1])
    y_range = max(1e-12, (y_max - y_min))
    base_offset = (0.016 if density > 3.0 else 0.012) * y_range

    # Sort left-to-right so we can stagger labels for very close bars
    patches_sorted = sorted(patches, key=lambda p: float(p.get_x()) + float(p.get_width()) / 2.0)
    prev_x: Optional[float] = None
    stagger_level = 0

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
        # If two bars are very close, stagger their labels vertically.
        if prev_x is None:
            stagger_level = 0
        else:
            close = abs(x - prev_x) < float(p.get_width()) * 1.25
            stagger_level = (stagger_level + 1) % 5 if close else 0
        prev_x = x

        # Also add a tiny horizontal jitter so rotated labels don't stack perfectly.
        jitter = 0.0
        if density > 3.0:
            jitter_levels = [-0.18, -0.09, 0.0, 0.09, 0.18]
            jitter = float(p.get_width()) * float(jitter_levels[stagger_level])

        offset = base_offset * (1.0 + 1.15 * float(stagger_level))
        if height >= 0:
            y_text = height + offset
            va = 'bottom'
        else:
            y_text = height - offset
            va = 'top'

        try:
            label = fmt.format(height)
        except Exception:
            label = str(height)

        ax.text(
            x + jitter,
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

    # Ensure labels are not clipped at the top.
    if max_label_y > y_max:
        ax.set_ylim(y_min, max_label_y + base_offset)

    # Add some headroom so the labeled region doesn't feel cramped.
    try:
        ax.margins(y=0.12 if density > 3.0 else 0.08)
        fig.tight_layout()
    except Exception:
        pass


def _annotate_stacked_totals(
    fig: plt.Figure,
    *,
    plot_style: Dict,
    fmt: Optional[str] = None,
    rotation: Optional[int] = None,
) -> None:
    """Annotate only the total height of each stacked bar."""
    if fig is None or not getattr(fig, 'axes', None):
        return

    ax = fig.axes[0]
    patches = [p for p in getattr(ax, 'patches', []) if hasattr(p, 'get_height')]
    if not patches:
        return

    xticks = getattr(ax, 'get_xticks', lambda: [])()
    n_groups = max(1, len(xticks))
    # Density is based on how many patches per group; for stacked bars we still
    # want compact formatting when there are many stacks.
    density = float(len(patches)) / float(n_groups)
    if fmt is None:
        fmt = '{:.2f}'
    if rotation is None:
        rotation = 90 if density > 4.0 else 0

    ylim = ax.get_ylim()
    y_min, y_max = float(ylim[0]), float(ylim[1])
    y_range = max(1e-12, (y_max - y_min))
    base_offset = 0.014 * y_range

    # Group stacked segments by bar x-position.
    totals_by_x: Dict[Tuple[float, float], float] = {}
    for p in patches:
        x = float(p.get_x())
        w = float(p.get_width())
        h = float(p.get_height())
        if not np.isfinite(h) or h == 0.0:
            continue
        key = (round(x, 6), round(w, 6))
        totals_by_x[key] = float(totals_by_x.get(key, 0.0) + h)

    max_label_y = y_max
    font_size = int(max(5, min(int(plot_style.get('tick_size', 10) - 2), 9)))
    for (x, w), total in totals_by_x.items():
        if not np.isfinite(total):
            continue
        x_center = float(x + (w / 2.0))
        y_text = float(total + base_offset)
        try:
            label = fmt.format(total)
        except Exception:
            label = str(total)

        ax.text(
            x_center,
            y_text,
            label,
            ha='center',
            va='bottom',
            rotation=rotation,
            fontsize=font_size,
            fontfamily=plot_style.get('font_family', None),
            clip_on=True,
        )
        max_label_y = max(max_label_y, y_text)

    if max_label_y > y_max:
        ax.set_ylim(y_min, max_label_y + base_offset)

    try:
        ax.margins(y=0.10)
        fig.tight_layout()
    except Exception:
        pass

def _generate_plots(
        *,
        config_path: Path,
        sample_metadata_path: Path,
        output_paths: dict,
        consolidated_for_metadata: Dict[str, Dict],
        grouped: Dict[str, Dict[float, List[Tuple[Path, pd.DataFrame, object]]]],
        sample_types: List[str],
        anchor_params: ImpactAnchorDetectionParams,
        anchors_by_file: Dict[Path, object],
        verbose: bool,
    ) -> List[str]:
    plots_created: List[str] = []
    plot_style = get_plot_style(config_path)

    # Color map: preserve sample order
    sample_colors: Dict[str, str] = {}
    for st in sample_types:
        sample_colors[st] = GetSampleTypeRepresentativeColor(sample_metadata_path, st)

    # Union of energies (stable, ascending)
    energies_union = sorted(
        {float(e) for st in sample_types for e in consolidated_for_metadata.get(st, {}).get('impact_energy_J', [])}
    )
    x_labels = [f"{e:g}J" for e in energies_union]

    def _align(series_energies: List[float], series_values: List[float]) -> np.ndarray:
        energy_to_value = {float(e): float(v) for e, v in zip(series_energies, series_values)}
        return np.array([energy_to_value.get(float(e), np.nan) for e in energies_union], dtype=float)

    metric_specs = [
        # U_abs_J is treated as total absorbed energy (U_abs_total)
        ('U_abs_J', 'Absorbed Energy, $U_{abs}$ (J)', 'impact_energy_U_abs'),
        ('U_rec_J', 'Recovered Energy, $U_{rec}$ (J)', 'impact_energy_U_rec'),
        ('U_diss_J', 'Dissipated Energy, $U_{diss}$ (J)', 'impact_energy_U_diss'),
        ('eta', 'Hysteresis Ratio, $\\eta$ (-)', 'impact_energy_eta'),
        ('SEA_abs_J_g', 'Specific Absorbed Energy, $SEA_{abs}$ (J/g)', 'impact_energy_SEA_abs'),
    ]

    for key, ylabel, stem in metric_specs:
        # Bar plot
        if key == 'U_abs_J':
            # Show absorbed energy contributions: U_peak + U_post-peak (stacked)
            y_stack: Dict[str, Dict[str, np.ndarray]] = {}
            for st in sample_types:
                data = consolidated_for_metadata.get(st, {})
                e_arr = data.get('impact_energy_J', [])
                u_peak = data.get('U_peak_J_mean', [])
                u_post = data.get('U_post_peak_J_mean', [])
                if not e_arr or not u_peak:
                    continue
                y_stack[st] = {
                    'U_peak': _align(e_arr, u_peak),
                    'U_post_peak': _align(e_arr, u_post) if u_post else np.zeros(len(energies_union)),
                }

            fig_bar = stacked_bar_plot_with_components(
                x_labels=x_labels,
                y_data_dict=y_stack,
                sample_colors=sample_colors,
                components_order=['U_peak', 'U_post_peak'],
                component_label_map={
                    'U_peak': 'U_peak',
                    'U_post_peak': 'U_post-peak',
                },
                xlabel='Impact Energy (J)',
                ylabel=ylabel,
                title=f'{ylabel} vs Impact Energy (U_peak + U_post-peak)',
                figsize=(14, 7),
                plot_style=plot_style,
            )
            # Label only totals for stacked bars to avoid clutter.
            _annotate_stacked_totals(fig_bar, plot_style=plot_style, fmt='{:.2f}')
        else:
            y_data_bar: Dict[str, Dict[str, np.ndarray]] = {}
            y_std_bar: Dict[str, Dict[str, np.ndarray]] = {}

            for st in sample_types:
                data = consolidated_for_metadata.get(st, {})
                e_arr = data.get('impact_energy_J', [])
                mean_arr = data.get(f'{key}_mean', [])
                std_arr = data.get(f'{key}_std', [])
                if not e_arr or not mean_arr:
                    continue

                y_data_bar[st] = {key: _align(e_arr, mean_arr)}
                y_std_bar[st] = {key: _align(e_arr, std_arr) if std_arr else np.zeros(len(energies_union))}

            fig_bar = combined_normalized_bar_plot_with_reference(
                x_data_dict=x_labels,
                y_data_dict=y_data_bar,
                y_std_data_dict=y_std_bar,
                sample_colors=sample_colors,
                xlabel='Impact Energy (J)',
                ylabel=ylabel,
                title=f'{ylabel} vs Impact Energy',
                figsize=(14, 7),
                log_scale=False,
                plot_style=plot_style,
                add_reference_plot=False,
            )
            _annotate_bar_values(fig_bar, plot_style=plot_style)
        save_figure(
            fig_bar,
            output_paths['plots'],
            filename=f'{stem}_bar',
            dpi=plot_style['dpi'],
            format=plot_style['format'],
        )
        plt.close(fig_bar)
        plots_created.append(f'{stem}_bar.{plot_style["format"]}')

        # Energy-trajectory plot with std
        x_dict = {st: np.array(consolidated_for_metadata[st]['impact_energy_J'], dtype=float) for st in sample_types}
        y_dict = {
            st: np.array(
                consolidated_for_metadata[st][f'{key}_mean' if key == 'eta' else f'{key}_mean'],
                dtype=float,
            )
            for st in sample_types
        }
        y_std_dict = {
            st: np.array(
                consolidated_for_metadata[st][f'{key}_std' if key == 'eta' else f'{key}_std'],
                dtype=float,
            )
            for st in sample_types
        }

        fig_xy = create_comparative_XY_plot(
            trajectory_data=consolidated_for_metadata,
            sample_colors=sample_colors,
            plot_style=plot_style,
            x_data_func=x_dict,
            y_data_func=y_dict,
            y_std_func=y_std_dict,
            title=f'{ylabel} Trajectory',
            x_label='Impact Energy (J)',
            y_label=ylabel,
            connect_points=True,
            figsize=(12, 9),
        )
        save_figure(
            fig_xy,
            output_paths['plots'],
            filename=f'{stem}_trajectory',
            dpi=plot_style['dpi'],
            format=plot_style['format'],
        )
        plt.close(fig_xy)
        plots_created.append(f'{stem}_trajectory.{plot_style["format"]}')

    # =================================================================
    # Normalized absorbed energy plot: U_abs_total / E_impact
    # =================================================================

    # This expresses how much of the nominal impact energy is absorbed
    # by the structure (dimensionless). Values > 1 can occur due to
    # measurement/integration differences and are left as-is.
    if energies_union:
        e_union = np.array(energies_union, dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            y_data_bar_norm: Dict[str, Dict[str, np.ndarray]] = {}
            y_std_bar_norm: Dict[str, Dict[str, np.ndarray]] = {}

            for st in sample_types:
                data = consolidated_for_metadata.get(st, {})
                e_arr = data.get('impact_energy_J', [])
                u_abs_total_mean = data.get('U_abs_total_J_mean', [])
                u_abs_total_std = data.get('U_abs_total_J_std', [])
                if not e_arr or not u_abs_total_mean:
                    continue

                u_abs_aligned = _align(e_arr, u_abs_total_mean)
                ratio = u_abs_aligned / e_union

                u_abs_std_aligned = (
                    _align(e_arr, u_abs_total_std) if u_abs_total_std else np.zeros(len(energies_union))
                )
                ratio_std = u_abs_std_aligned / e_union

                y_data_bar_norm[st] = {'U_abs_over_E': ratio}
                y_std_bar_norm[st] = {'U_abs_over_E': ratio_std}

        if y_data_bar_norm:
            fig_bar = combined_normalized_bar_plot_with_reference(
                x_data_dict=x_labels,
                y_data_dict=y_data_bar_norm,
                y_std_data_dict=y_std_bar_norm,
                sample_colors=sample_colors,
                xlabel='Impact Energy (J)',
                ylabel='Normalized Absorbed Energy, $U_{abs}/E_{impact}$ (-)',
                title='Normalized Absorbed Energy vs Impact Energy',
                figsize=(14, 7),
                log_scale=False,
                plot_style=plot_style,
                add_reference_plot=False,
            )
            _annotate_bar_values(fig_bar, plot_style=plot_style)
            save_figure(
                fig_bar,
                output_paths['plots'],
                filename='impact_energy_U_abs_over_E_bar',
                dpi=plot_style['dpi'],
                format=plot_style['format'],
            )
            plt.close(fig_bar)
            plots_created.append(f'impact_energy_U_abs_over_E_bar.{plot_style["format"]}')

    # =================================================================
    # Result plots: instrument-only (Calculated energy channel)
    # =================================================================

    calc_metric_specs = [
        # U_abs_calc_J is treated as total absorbed energy from instrument channel.
        ('U_abs_calc_J', 'Calculated Absorbed Energy, $U_{abs}$ (J)', 'impact_energy_U_abs_calc'),
        ('U_rec_calc_J', 'Calculated Recovery Energy, $U_{rec}$ (J)', 'impact_energy_U_rec_calc'),
        ('U_diss_calc_J', 'Calculated Dissipated Energy, $U_{diss}$ (J)', 'impact_energy_U_diss_calc'),
    ]

    for key, ylabel, stem in calc_metric_specs:
        # Bar plot
        if key == 'U_abs_calc_J':
            # Show absorbed energy contributions: U_peak_calc + U_post-peak_calc (stacked)
            y_stack: Dict[str, Dict[str, np.ndarray]] = {}
            for st in sample_types:
                data = consolidated_for_metadata.get(st, {})
                e_arr = data.get('impact_energy_J', [])
                u_peak = data.get('U_peak_calc_J_mean', [])
                u_post = data.get('U_post_peak_calc_J_mean', [])
                if not e_arr or not u_peak:
                    continue
                y_stack[st] = {
                    'U_peak_calc': _align(e_arr, u_peak),
                    'U_post_peak_calc': _align(e_arr, u_post) if u_post else np.zeros(len(energies_union)),
                }

            if not y_stack:
                continue

            fig_bar = stacked_bar_plot_with_components(
                x_labels=x_labels,
                y_data_dict=y_stack,
                sample_colors=sample_colors,
                components_order=['U_peak_calc', 'U_post_peak_calc'],
                component_label_map={
                    'U_peak_calc': 'U_peak (calc)',
                    'U_post_peak_calc': 'U_post-peak (calc)',
                },
                xlabel='Impact Energy (J)',
                ylabel=ylabel,
                title=f'{ylabel} vs Impact Energy (calc: U_peak + U_post-peak)',
                figsize=(14, 7),
                plot_style=plot_style,
            )
            _annotate_stacked_totals(fig_bar, plot_style=plot_style, fmt='{:.2f}')
        else:
            y_data_bar: Dict[str, Dict[str, np.ndarray]] = {}
            y_std_bar: Dict[str, Dict[str, np.ndarray]] = {}
            for st in sample_types:
                data = consolidated_for_metadata.get(st, {})
                e_arr = data.get('impact_energy_J', [])
                mean_arr = data.get(f'{key}_mean', [])
                std_arr = data.get(f'{key}_std', [])
                if not e_arr or not mean_arr:
                    continue

                y_data_bar[st] = {key: _align(e_arr, mean_arr)}
                y_std_bar[st] = {key: _align(e_arr, std_arr) if std_arr else np.zeros(len(energies_union))}

            if not y_data_bar:
                continue

            fig_bar = combined_normalized_bar_plot_with_reference(
                x_data_dict=x_labels,
                y_data_dict=y_data_bar,
                y_std_data_dict=y_std_bar,
                sample_colors=sample_colors,
                xlabel='Impact Energy (J)',
                ylabel=ylabel,
                title=f'{ylabel} vs Impact Energy (Calculated channel)',
                figsize=(14, 7),
                log_scale=False,
                plot_style=plot_style,
                add_reference_plot=False,
            )
            _annotate_bar_values(fig_bar, plot_style=plot_style)

        save_figure(
            fig_bar,
            output_paths['plots'],
            filename=f'{stem}_bar',
            dpi=plot_style['dpi'],
            format=plot_style['format'],
        )
        plt.close(fig_bar)
        plots_created.append(f'{stem}_bar.{plot_style["format"]}')

        # Trajectory plot (mean ± std)
        fig, ax = plt.subplots(figsize=(12, 9))
        for st in sample_types:
            data = consolidated_for_metadata.get(st, {})
            e_arr = np.array(data.get('impact_energy_J', []), dtype=float)
            y_mean = np.array(data.get(f'{key}_mean', []), dtype=float)
            y_std = np.array(data.get(f'{key}_std', []), dtype=float)
            if e_arr.size == 0 or y_mean.size == 0:
                continue

            color = sample_colors.get(st, None)
            ax.errorbar(
                e_arr,
                y_mean,
                yerr=y_std if y_std.size == y_mean.size else None,
                color=color,
                linestyle='-',
                marker='o',
                linewidth=2.2,
                capsize=3,
                label=st,
            )

        if not ax.lines:
            plt.close(fig)
            continue

        ax.set_xlabel('Impact Energy (J)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_ylabel(ylabel, fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_title(
            f'{ylabel} Trajectory (Calculated channel)',
            fontsize=plot_style['title_size'],
            fontfamily=plot_style['font_family'],
        )
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.legend(loc='best', fontsize=plot_style['legend_size'], framealpha=0.9)
        plt.tight_layout()

        save_figure(
            fig,
            output_paths['plots'],
            filename=f'{stem}_trajectory',
            dpi=plot_style['dpi'],
            format=plot_style['format'],
        )
        plt.close(fig)
        plots_created.append(f'{stem}_trajectory.{plot_style["format"]}')

    # =================================================================
    # Result plots: compare ours vs instrument (Calculated energy)
    # =================================================================

    compare_specs = [
        (
            'U_abs_J',
            'U_abs_calc_J',
            'Absorbed Energy, $U_{abs}$ (J)',
            'impact_energy_U_abs_ours_vs_calc',
        ),
        (
            'U_diss_J',
            'U_diss_calc_J',
            'Dissipated Energy, $U_{diss}$ (J)',
            'impact_energy_U_diss_ours_vs_calc',
        ),
    ]

    for ours_key, calc_key, ylabel, stem in compare_specs:
        y_data_bar: Dict[str, Dict[str, np.ndarray]] = {}
        y_std_bar: Dict[str, Dict[str, np.ndarray]] = {}

        for st in sample_types:
            data = consolidated_for_metadata.get(st, {})
            e_arr = data.get('impact_energy_J', [])
            ours_mean = data.get(f'{ours_key}_mean', [])
            ours_std = data.get(f'{ours_key}_std', [])
            calc_mean = data.get(f'{calc_key}_mean', [])
            calc_std = data.get(f'{calc_key}_std', [])
            if not e_arr or not ours_mean or not calc_mean:
                continue

            y_data_bar[st] = {
                'ours': _align(e_arr, ours_mean),
                'calc': _align(e_arr, calc_mean),
            }
            y_std_bar[st] = {
                'ours': _align(e_arr, ours_std) if ours_std else np.zeros(len(energies_union)),
                'calc': _align(e_arr, calc_std) if calc_std else np.zeros(len(energies_union)),
            }

        fig_bar = combined_normalized_bar_plot_with_reference(
            x_data_dict=x_labels,
            y_data_dict=y_data_bar,
            y_std_data_dict=y_std_bar,
            sample_colors=sample_colors,
            xlabel='Impact Energy (J)',
            ylabel=ylabel,
            title=f'{ylabel} (ours vs calc) vs Impact Energy',
            figsize=(14, 7),
            log_scale=False,
            plot_style=plot_style,
            add_reference_plot=False,
            category_label_map={'ours': 'Ours', 'calc': 'Calculated'},
        )
        _annotate_bar_values(fig_bar, plot_style=plot_style)
        save_figure(
            fig_bar,
            output_paths['plots'],
            filename=f'{stem}_bar',
            dpi=plot_style['dpi'],
            format=plot_style['format'],
        )
        plt.close(fig_bar)
        plots_created.append(f'{stem}_bar.{plot_style["format"]}')

        # Trajectory comparison plot
        fig, ax = plt.subplots(figsize=(12, 9))
        for st in sample_types:
            data = consolidated_for_metadata.get(st, {})
            e_arr = np.array(data.get('impact_energy_J', []), dtype=float)
            if e_arr.size == 0:
                continue
            ours_mean = np.array(data.get(f'{ours_key}_mean', []), dtype=float)
            ours_std = np.array(data.get(f'{ours_key}_std', []), dtype=float)
            calc_mean = np.array(data.get(f'{calc_key}_mean', []), dtype=float)
            calc_std = np.array(data.get(f'{calc_key}_std', []), dtype=float)
            if ours_mean.size == 0 or calc_mean.size == 0:
                continue

            color = sample_colors.get(st, None)
            ax.errorbar(
                e_arr,
                ours_mean,
                yerr=ours_std if ours_std.size == ours_mean.size else None,
                color=color,
                linestyle='-',
                marker='o',
                linewidth=2.2,
                capsize=3,
                label=f'{st} (ours)',
            )
            ax.errorbar(
                e_arr,
                calc_mean,
                yerr=calc_std if calc_std.size == calc_mean.size else None,
                color=color,
                linestyle='--',
                marker='s',
                linewidth=2.2,
                capsize=3,
                label=f'{st} (calc)',
            )

        ax.set_xlabel('Impact Energy (J)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_ylabel(ylabel, fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
        ax.set_title(
            f'{ylabel} (ours vs calc) Trajectory',
            fontsize=plot_style['title_size'],
            fontfamily=plot_style['font_family'],
        )
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.legend(loc='best', fontsize=plot_style['legend_size'], framealpha=0.9)
        plt.tight_layout()

        save_figure(
            fig,
            output_paths['plots'],
            filename=f'{stem}_trajectory',
            dpi=plot_style['dpi'],
            format=plot_style['format'],
        )
        plt.close(fig)
        plots_created.append(f'{stem}_trajectory.{plot_style["format"]}')

    # =================================================================
    # Diagnostic plots: load-displacement per (sample, energy)
    # =================================================================

    for sample_type in sample_types:
        for energy_J, tests in grouped[sample_type].items():
            if len(tests) == 0:
                continue

            fig, ax = plt.subplots(figsize=(12, 8))
            cycle_colors = plt.rcParams.get('axes.prop_cycle', None)
            palette = (
                cycle_colors.by_key().get('color', [])
                if cycle_colors is not None and hasattr(cycle_colors, 'by_key')
                else []
            )
            if not palette:
                palette = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']

            anchor_color_map = {
                'idx_contact_start': palette[0 % len(palette)],
                'idx_f_peak': palette[0 % len(palette)],
                'idx_f_first0': palette[1 % len(palette)],
                'idx_overtravel_max': palette[2 % len(palette)],
                'idx_sep': palette[3 % len(palette)],
                'idx_contact_end': palette[4 % len(palette)],
            }
            anchor_labels_added: set[str] = set()
            for file_path, df, _test_id in tests:
                try:
                    displacement = df['(mm)'].to_numpy(dtype=float)
                    force = df['(N normalized)'].to_numpy(dtype=float)
                    ecalc: Optional[np.ndarray] = None
                    vel: Optional[np.ndarray] = None
                    impulse: Optional[np.ndarray] = None
                    if 'Calculated energy (J)' in df.columns:
                        ecalc = df['Calculated energy (J)'].to_numpy(dtype=float)
                    if 'Calculated velocity (m/s)' in df.columns:
                        vel = df['Calculated velocity (m/s)'].to_numpy(dtype=float)
                    if 'Calculated impulse (Ns)' in df.columns:
                        impulse = df['Calculated impulse (Ns)'].to_numpy(dtype=float)

                    mask = np.isfinite(displacement) & np.isfinite(force)
                    if ecalc is not None:
                        mask = mask & np.isfinite(ecalc)
                    if vel is not None:
                        mask = mask & np.isfinite(vel)
                    if impulse is not None:
                        mask = mask & np.isfinite(impulse)
                    displacement = displacement[mask]
                    force = force[mask]
                    if ecalc is not None:
                        ecalc = ecalc[mask]
                    if vel is not None:
                        vel = vel[mask]
                    if impulse is not None:
                        impulse = impulse[mask]
                    if displacement.size < 5:
                        continue

                    anchors = anchors_by_file.get(file_path)
                    if anchors is None:
                        # Fallback (should be rare): compute anchors if the metric pass skipped this file.
                        anchors = detect_impact_anchors(
                            displacement,
                            force,
                            impulse=impulse,
                            velocity=vel,
                            params=anchor_params,
                        )
                    idx_f_peak = anchors.idx_f_peak
                    idx_f_first0 = anchors.idx_f_first0
                    idx_overtravel_max = anchors.idx_overtravel_max
                    idx_sep = anchors.idx_sep
                    idx_contact_start = getattr(anchors, 'idx_contact_start', 0)
                    idx_contact_end = getattr(anchors, 'idx_contact_end', idx_sep)

                    ax.plot(displacement, force, linewidth=1.8, alpha=0.8, label=file_path.stem)

                    anchor_specs = [
                        ('idx_contact_start', idx_contact_start, (0, (2, 2)), 2.4, 0.65),
                        ('idx_f_peak', idx_f_peak, '-', 2.6, 0.65),
                        ('idx_f_first0', idx_f_first0, '--', 2.6, 0.65),
                        ('idx_overtravel_max', idx_overtravel_max, ':', 2.6, 0.65),
                        ('idx_contact_end', idx_contact_end, (0, (5, 2)), 2.8, 0.70),
                        ('idx_sep', idx_sep, '-.', 3.0, 0.75),
                    ]

                    for name, idx, linestyle, lw, alpha in anchor_specs:
                        idx = max(0, min(int(idx), displacement.size - 1))
                        label = name if name not in anchor_labels_added else '_nolegend_'
                        ax.axvline(
                            displacement[idx],
                            color=anchor_color_map.get(name, None),
                            linestyle=linestyle,
                            linewidth=lw,
                            alpha=alpha,
                            label=label,
                        )
                        anchor_labels_added.add(name)

                    label = 'F_peak point' if 'F_peak point' not in anchor_labels_added else '_nolegend_'
                    ax.scatter(
                        [displacement[max(0, min(idx_f_peak, displacement.size - 1))]],
                        [force[max(0, min(idx_f_peak, force.size - 1))]],
                        s=35,
                        alpha=0.8,
                        color='orchid',
                        label=label,
                    )
                    anchor_labels_added.add('F_peak point')

                    # -------------------------------------------------
                    # Per-test diagnostic: E_calc vs our integrated energy
                    # -------------------------------------------------
                    if ecalc is not None and ecalc.size == displacement.size:
                        idx_f_peak_i = max(0, min(int(idx_f_peak), displacement.size - 1))
                        idx_delta_max_i = max(0, min(int(getattr(anchors, 'idx_delta_max', idx_f_peak_i)), displacement.size - 1))
                        idx_contact_start_i = max(
                            0,
                            min(
                                int(getattr(anchors, 'idx_contact_start', 0)),
                                displacement.size - 1,
                            ),
                        )
                        idx_sep_i = max(0, min(int(idx_sep), displacement.size - 1))
                        if idx_sep_i < idx_delta_max_i:
                            idx_sep_i = idx_delta_max_i

                        e_adj, e_metrics = _extract_instrument_energy_metrics(
                            ecalc,
                            idx_f_peak=idx_f_peak_i,
                            idx_sep=idx_sep_i,
                            idx_for_polarity_check=idx_delta_max_i,
                        )
                        if e_adj is None:
                            continue

                        # Our signed cumulative work vs displacement (N*mm -> J)
                        e_ours_j = compute_cumulative_energy_from_force_displacement(displacement, force)

                        u_peak_calc = float(e_metrics['U_peak_calc_J'])
                        u_abs_total_calc = float(e_metrics['U_abs_total_calc_J'])
                        u_diss_calc = float(e_metrics['U_diss_calc_J'])
                        u_rec_calc = float(e_metrics['U_rec_calc_J'])
                        flip = bool(float(e_metrics.get('Ecalc_polarity_flipped', 0.0)) > 0.5)

                        fig2, (ax_fd, ax_e) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
                        ax_fd.plot(displacement, force, linewidth=1.8, alpha=0.85, color='C0')
                        ax_fd.axvline(
                            displacement[idx_contact_start_i],
                            color=anchor_color_map.get('idx_contact_start'),
                            linestyle=(0, (2, 2)),
                            linewidth=2.0,
                            alpha=0.7,
                        )
                        ax_fd.axvline(displacement[idx_f_peak_i], color=anchor_color_map.get('idx_f_peak'), linewidth=2.0, alpha=0.7)
                        ax_fd.axvline(displacement[idx_delta_max_i], color='C2', linestyle='--', linewidth=2.0, alpha=0.7)
                        ax_fd.axvline(
                            displacement[
                                max(
                                    0,
                                    min(
                                        int(getattr(anchors, 'idx_contact_end', idx_sep_i)),
                                        displacement.size - 1,
                                    ),
                                )
                            ],
                            color=anchor_color_map.get('idx_contact_end'),
                            linestyle=(0, (5, 2)),
                            linewidth=2.2,
                            alpha=0.75,
                        )
                        ax_fd.axvline(displacement[idx_sep_i], color=anchor_color_map.get('idx_sep'), linestyle='-.', linewidth=2.2, alpha=0.75)
                        ax_fd.set_ylabel('Force (N)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
                        ax_fd.grid(True, alpha=0.25, linestyle='--')

                        ax_e.plot(displacement, e_adj, linewidth=1.8, alpha=0.9, label='Calculated energy (J)')
                        ax_e.plot(displacement, e_ours_j, linewidth=1.8, alpha=0.9, label='Our ∫F·dδ (J)')
                        ax_e.axvline(
                            displacement[idx_contact_start_i],
                            color=anchor_color_map.get('idx_contact_start'),
                            linestyle=(0, (2, 2)),
                            linewidth=2.0,
                            alpha=0.7,
                            label='idx_contact_start',
                        )
                        ax_e.axvline(displacement[idx_f_peak_i], color=anchor_color_map.get('idx_f_peak'), linewidth=2.0, alpha=0.7)
                        ax_e.axvline(displacement[idx_delta_max_i], color='C2', linestyle='--', linewidth=2.0, alpha=0.7)
                        ax_e.axvline(
                            displacement[
                                max(
                                    0,
                                    min(
                                        int(getattr(anchors, 'idx_contact_end', idx_sep_i)),
                                        displacement.size - 1,
                                    ),
                                )
                            ],
                            color=anchor_color_map.get('idx_contact_end'),
                            linestyle=(0, (5, 2)),
                            linewidth=2.2,
                            alpha=0.75,
                            label='idx_contact_end',
                        )
                        ax_e.axvline(displacement[idx_sep_i], color=anchor_color_map.get('idx_sep'), linestyle='-.', linewidth=2.2, alpha=0.75)
                        ax_e.set_xlabel('Displacement (mm)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
                        ax_e.set_ylabel('Energy (J)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
                        ax_e.grid(True, alpha=0.25, linestyle='--')
                        ax_e.legend(loc='best', fontsize=max(8, plot_style['legend_size'] - 1), framealpha=0.9)

                        fig2.suptitle(
                            f'Impact Energy Diagnostic: {file_path.name}\n'
                            f'U_peak_calc={u_peak_calc:.3f} J, U_abs_total_calc={u_abs_total_calc:.3f} J, '
                            f'U_rec_calc={u_rec_calc:.3f} J, U_diss_calc={u_diss_calc:.3f} J'
                            + (' (polarity flipped)' if flip else ''),
                            fontsize=plot_style['title_size'],
                            fontfamily=plot_style['font_family'],
                        )
                        plt.tight_layout()

                        save_figure(
                            fig2,
                            output_paths['diagnostic_plots'],
                            filename=f'impact_diag_energy_compare_{file_path.stem}',
                            dpi=plot_style['diagnostic_dpi'],
                            format=plot_style['diagnostic_format'],
                        )
                        plt.close(fig2)
                        plots_created.append(
                            f'impact_diag_energy_compare_{file_path.stem}.{plot_style["diagnostic_format"]}'
                        )
                except Exception as e:
                    if verbose:
                        print(f"Warning: diagnostic plot skip {file_path.name}: {e}")

            ax.set_xlabel(
                'Displacement (mm)',
                fontsize=plot_style['label_size'],
                fontfamily=plot_style['font_family'],
            )
            ax.set_ylabel(
                'Force (N)',
                fontsize=plot_style['label_size'],
                fontfamily=plot_style['font_family'],
            )
            ax.set_title(
                f'Impact Diagnostic: {sample_type} @ {energy_J:g}J\nVertical lines: extracted separation ($\\delta_{{res}}$)',
                fontsize=plot_style['title_size'],
                fontfamily=plot_style['font_family'],
            )
            ax.grid(True, alpha=0.25, linestyle='--')
            ax.legend(loc='best', fontsize=max(8, plot_style['legend_size'] - 2), framealpha=0.9)
            plt.tight_layout()

            save_figure(
                fig,
                output_paths['diagnostic_plots'],
                filename=f'impact_diag_{sample_type}_E{energy_J:g}J_force_displacement',
                dpi=plot_style['diagnostic_dpi'],
                format=plot_style['diagnostic_format'],
            )
            plt.close(fig)
            plots_created.append(
                f'impact_diag_{sample_type}_E{energy_J:g}J_force_displacement.{plot_style["diagnostic_format"]}'
            )

    return plots_created

def _compute_per_test_metrics(
    df: pd.DataFrame,
    anchor_params: ImpactAnchorDetectionParams,
    *,
    mass_g: Optional[float] = None,
    verbose: bool = False,
    context: str = '',
) -> Tuple[Dict[str, float], object]:
    # Canonical columns required
    displacement = df['(mm)'].to_numpy(dtype=float)
    force = df['(N normalized)'].to_numpy(dtype=float)
    ecalc: Optional[np.ndarray] = None
    vel: Optional[np.ndarray] = None
    impulse: Optional[np.ndarray] = None
    if 'Calculated energy (J)' in df.columns:
        ecalc = df['Calculated energy (J)'].to_numpy(dtype=float)
    if 'Calculated velocity (m/s)' in df.columns:
        vel = df['Calculated velocity (m/s)'].to_numpy(dtype=float)
    if 'Calculated impulse (Ns)' in df.columns:
        impulse = df['Calculated impulse (Ns)'].to_numpy(dtype=float)

    if displacement.size < 5 or force.size < 5:
        raise ValueError('Not enough data points for energy integration')

    # Drop NaNs in a conservative, paired way
    mask = np.isfinite(displacement) & np.isfinite(force)
    if ecalc is not None:
        mask = mask & np.isfinite(ecalc)
    if vel is not None:
        mask = mask & np.isfinite(vel)
    if impulse is not None:
        mask = mask & np.isfinite(impulse)
    displacement = displacement[mask]
    force = force[mask]
    if ecalc is not None:
        ecalc = ecalc[mask]
    if vel is not None:
        vel = vel[mask]
    if impulse is not None:
        impulse = impulse[mask]

    if displacement.size < 5:
        raise ValueError('Not enough finite points for energy integration')

    anchors = detect_impact_anchors(
        displacement,
        force,
        impulse=impulse,
        velocity=vel,
        params=anchor_params,
    )
    idx_f_peak = anchors.idx_f_peak
    idx_f_first0 = anchors.idx_f_first0
    idx_overtravel_max = anchors.idx_overtravel_max
    overtravel = anchors.overtravel
    idx_delta_max = anchors.idx_delta_max
    idx_sep = anchors.idx_sep
    idx_delta_min = anchors.idx_delta_min
    idx_contact_end = getattr(anchors, 'idx_contact_end', idx_sep)
    stability_band = anchors.force_stability_band
    max_force = anchors.max_force

    if verbose:
        rebound = idx_delta_min is not None
        prefix = f"[{context}] " if context else ""
        print(f"{prefix}anchors: rebound={rebound}")

    # Ensure slices are well-ordered for integration.
    idx_delta_max = max(0, min(idx_delta_max, displacement.size - 1))
    idx_sep = max(0, min(idx_sep, displacement.size - 1))
    idx_f_peak = max(0, min(idx_f_peak, displacement.size - 1))
    idx_contact_end = max(0, min(int(idx_contact_end), displacement.size - 1))
    if idx_sep < idx_f_peak:
        idx_sep = idx_f_peak

    # -----------------------------------------------------------------
    # Step 4: Energy segmentation (J)
    # -----------------------------------------------------------------
    # Use signed cumulative work vs displacement (N*mm -> J)
    e_ours_j = compute_cumulative_energy_from_force_displacement(displacement, force)
    e0 = float(e_ours_j[0]) if e_ours_j.size else 0.0

    u_peak_J = float(e_ours_j[int(idx_f_peak)] - e0) if e_ours_j.size else float('nan')
    u_abs_total_J = compute_u_abs_total_j(
        displacement,
        force,
        idx_delta_max=int(idx_delta_max),
        e_ours_j=e_ours_j,
    )
    u_post_peak_J = float(u_abs_total_J - u_peak_J) if np.isfinite(u_abs_total_J) and np.isfinite(u_peak_J) else float('nan')
    if np.isfinite(u_post_peak_J) and u_post_peak_J < 0:
        u_post_peak_J = 0.0

    is_rebound = idx_delta_min is not None
    u_rec_J = compute_u_rec_j(
        displacement,
        force,
        idx_delta_max=int(idx_delta_max),
        idx_contact_end=int(idx_contact_end),
        is_rebound=bool(is_rebound),
    )

    u_diss_J = float(u_abs_total_J - u_rec_J) if np.isfinite(u_abs_total_J) and np.isfinite(u_rec_J) else float('nan')
    eta = (u_diss_J / u_abs_total_J) if np.isfinite(u_abs_total_J) and u_abs_total_J > 0 else float('nan')

    sea_abs_J_g = float('nan')
    if mass_g is not None and np.isfinite(float(mass_g)) and float(mass_g) > 0 and np.isfinite(u_abs_total_J):
        # mass is in g; SEA is J/g (= kJ/kg)
        sea_abs_J_g = float(u_abs_total_J / float(mass_g))

    # Backwards-compatible alias (existing outputs/plots expect U_abs_J)
    u_abs_J = u_abs_total_J

    # Instrument-derived energy segmentation from "Calculated energy (J)"
    ecalc_polarity_flipped = 0.0
    u_peak_calc_J = float('nan')
    u_abs_total_calc_J = float('nan')
    u_post_peak_calc_J = float('nan')
    u_diss_calc_J = float('nan')
    u_rec_calc_J = float('nan')
    ecalc_f_peak_J = float('nan')
    if ecalc is not None and ecalc.size == displacement.size and ecalc.size > 0:
        _e_adj, e_metrics = _extract_instrument_energy_metrics(
            ecalc,
            idx_f_peak=int(idx_f_peak),
            idx_sep=int(idx_sep),
            idx_for_polarity_check=int(idx_f_first0),
        )
        ecalc_f_peak_J = float(e_metrics['Ecalc_Fpeak_J'])
        u_peak_calc_J = float(e_metrics['U_peak_calc_J'])
        u_abs_total_calc_J = float(e_metrics['U_abs_total_calc_J'])
        u_post_peak_calc_J = float(e_metrics['U_post_peak_calc_J'])
        u_diss_calc_J = float(e_metrics['U_diss_calc_J'])
        u_rec_calc_J = float(e_metrics['U_rec_calc_J'])
        ecalc_polarity_flipped = float(e_metrics['Ecalc_polarity_flipped'])

    # Backwards-compatible alias for existing plots
    u_abs_calc_J = u_abs_total_calc_J

    delta_res_mm = float(displacement[idx_sep])
    delta_contact_end_mm = float(displacement[idx_contact_end])
    rebound_magnitude_mm = float('nan')
    if idx_delta_min is not None:
        rebound_magnitude_mm = float(displacement[idx_f_peak] - displacement[int(idx_delta_min)])

    return {
        'delta_max_mm': float(displacement[idx_delta_max]),
        'delta_res_mm': delta_res_mm,
        'delta_contact_end_mm': delta_contact_end_mm,
        'rebound_magnitude_mm': rebound_magnitude_mm,
        'overtravel': float(1.0 if overtravel else 0.0),
        'delta_overtravel_max_mm': float(displacement[idx_overtravel_max]),
        'delta_f_peak_mm': float(displacement[idx_f_peak]),
        'delta_f_first0_mm': float(displacement[idx_f_first0]),
        'force_stability_band_N_normalized': float(stability_band),
        'force_stability_window_samples': int(anchor_params.force_moving_avg_window),
        'force_stable_samples': int(anchor_params.force_stable_samples),
        'max_force_N_normalized': max_force,
        'U_peak_J': float(u_peak_J),
        'U_post_peak_J': float(u_post_peak_J),
        'U_abs_total_J': float(u_abs_total_J),
        'U_abs_J': float(u_abs_J),
        'U_rec_J': float(u_rec_J),
        'U_diss_J': float(u_diss_J),
        'eta': float(eta),
        'SEA_abs_J_g': float(sea_abs_J_g),
        'Ecalc_Fpeak_J': float(ecalc_f_peak_J),
        'U_peak_calc_J': float(u_peak_calc_J),
        'U_post_peak_calc_J': float(u_post_peak_calc_J),
        'U_abs_total_calc_J': float(u_abs_total_calc_J),
        'U_rec_calc_J': float(u_rec_calc_J),
        'U_abs_calc_J': float(u_abs_calc_J),
        'U_diss_calc_J': float(u_diss_calc_J),
        'Ecalc_polarity_flipped': float(ecalc_polarity_flipped),
        'U_abs_calc_minus_ours_J': float(u_abs_calc_J - u_abs_J) if np.isfinite(u_abs_calc_J) else float('nan'),
        'U_diss_calc_minus_ours_J': float(u_diss_calc_J - u_diss_J) if np.isfinite(u_diss_calc_J) else float('nan'),
    }, anchors

def run_energy_dissipation_analysis(
    config_path: Path,
    *,
    verbose: bool = False,
    no_plots: bool = False,
) -> dict:
    """Compute Energy Dissipation Metrics for Impact tests."""

    # Ensure config_path points to analysis_config.json
    if config_path.is_dir():
        config_path = config_path / 'analysis_config.json'

    config = load_json(config_path)

    impact_energy_cfg = config.get('impact_energy', {}) or {}

    anchor_params = ImpactAnchorDetectionParams(
        force_stability_band=resolve_force_stability_band(impact_energy_cfg),
    )
    print(f"force_stability_band: {anchor_params.force_stability_band} N normalized")
    sample_metadata_path = Path(config['sample_metadata_path'])
    if not sample_metadata_path.is_absolute():
        sample_metadata_path = (Path.cwd() / sample_metadata_path).resolve()

    # Load Impact data (Phase 1 standardizes the canonical columns)
    impact_data_by_sample = GetData(config_path, 'Impact', organize_by_sample=True)
    grouped = group_impact_data_by_energy(impact_data_by_sample, strict=True)

    # Output structure
    output_paths = get_analysis_output_folder(config_path, category='impact', analysis_name='energy')

    # Aggregate: sample -> energy -> replicate metrics
    per_sample: Dict[str, Dict] = {}
    consolidated_for_metadata: Dict[str, Dict] = {}
    anchors_by_file: Dict[Path, object] = {}

    sample_types_in_order = GetSampleTypes(config_path)
    sample_types = [s for s in sample_types_in_order if s in grouped]

    for sample_type in sample_types:
        # Mass (g) for SEA computation
        mass_g: Optional[float] = None
        try:
            md = GetSampleMetadata(sample_type, sample_metadata_path)
            mass_val = md.get('mass', None)
            mass_g = float(mass_val) if mass_val is not None else None
        except Exception:
            mass_g = None

        by_energy = grouped[sample_type]
        energies = list(by_energy.keys())

        energy_summary: Dict[float, Dict] = {}

        u_peak_means: List[float] = []
        u_peak_stds: List[float] = []
        u_post_peak_means: List[float] = []
        u_post_peak_stds: List[float] = []
        u_abs_total_means: List[float] = []
        u_abs_total_stds: List[float] = []
        u_abs_means: List[float] = []
        u_abs_stds: List[float] = []
        u_rec_means: List[float] = []
        u_rec_stds: List[float] = []
        u_diss_means: List[float] = []
        u_diss_stds: List[float] = []
        eta_means: List[float] = []
        eta_stds: List[float] = []
        sea_abs_means: List[float] = []
        sea_abs_stds: List[float] = []
        delta_res_means: List[float] = []
        delta_res_stds: List[float] = []
        delta_contact_end_means: List[float] = []
        delta_contact_end_stds: List[float] = []
        rebound_mag_means: List[float] = []
        rebound_mag_stds: List[float] = []
        overtravel_means: List[float] = []
        overtravel_stds: List[float] = []
        delta_overtravel_max_means: List[float] = []
        delta_overtravel_max_stds: List[float] = []
        ecalc_fpeak_means: List[float] = []
        ecalc_fpeak_stds: List[float] = []
        u_peak_calc_means: List[float] = []
        u_peak_calc_stds: List[float] = []
        u_post_peak_calc_means: List[float] = []
        u_post_peak_calc_stds: List[float] = []
        u_abs_total_calc_means: List[float] = []
        u_abs_total_calc_stds: List[float] = []
        u_rec_calc_means: List[float] = []
        u_rec_calc_stds: List[float] = []
        u_abs_calc_means: List[float] = []
        u_abs_calc_stds: List[float] = []
        u_diss_calc_means: List[float] = []
        u_diss_calc_stds: List[float] = []
        u_abs_calc_minus_ours_means: List[float] = []
        u_abs_calc_minus_ours_stds: List[float] = []
        u_diss_calc_minus_ours_means: List[float] = []
        u_diss_calc_minus_ours_stds: List[float] = []
        n_reps: List[int] = []

        for energy_J in energies:
            tests = by_energy[energy_J]
            metrics_list: List[Dict[str, float]] = []

            for file_path, df, _test_id in tests:
                try:
                    metrics, anchors = _compute_per_test_metrics(
                        df,
                        anchor_params=anchor_params,
                        mass_g=mass_g,
                        verbose=verbose,
                        context=f"{sample_type} {energy_J:g}J {file_path.name}",
                    )
                    metrics_list.append(metrics)
                    anchors_by_file[file_path] = anchors
                except Exception as e:
                    if verbose:
                        print(f"Warning: skipping {file_path.name}: {e}")

            if len(metrics_list) == 0:
                continue

            def _mean_std(key: str) -> Tuple[float, float]:
                arr = np.array([m[key] for m in metrics_list], dtype=float)
                if not np.any(np.isfinite(arr)):
                    return float('nan'), float('nan')
                mean = float(np.nanmean(arr))
                std = float(np.nanstd(arr, ddof=1)) if arr.size > 1 else 0.0
                return mean, std

            u_abs_mean, u_abs_std = _mean_std('U_abs_J')
            u_peak_mean, u_peak_std = _mean_std('U_peak_J')
            u_post_peak_mean, u_post_peak_std = _mean_std('U_post_peak_J')
            u_abs_total_mean, u_abs_total_std = _mean_std('U_abs_total_J')
            u_rec_mean, u_rec_std = _mean_std('U_rec_J')
            u_diss_mean, u_diss_std = _mean_std('U_diss_J')
            eta_mean, eta_std = _mean_std('eta')
            sea_abs_mean, sea_abs_std = _mean_std('SEA_abs_J_g')
            delta_res_mean, delta_res_std = _mean_std('delta_res_mm')
            delta_contact_end_mean, delta_contact_end_std = _mean_std('delta_contact_end_mm')
            rebound_mag_mean, rebound_mag_std = _mean_std('rebound_magnitude_mm')
            overtravel_mean, overtravel_std = _mean_std('overtravel')
            delta_overtravel_max_mean, delta_overtravel_max_std = _mean_std('delta_overtravel_max_mm')

            ecalc_fpeak_mean, ecalc_fpeak_std = _mean_std('Ecalc_Fpeak_J')
            u_peak_calc_mean, u_peak_calc_std = _mean_std('U_peak_calc_J')
            u_post_peak_calc_mean, u_post_peak_calc_std = _mean_std('U_post_peak_calc_J')
            u_abs_total_calc_mean, u_abs_total_calc_std = _mean_std('U_abs_total_calc_J')
            u_rec_calc_mean, u_rec_calc_std = _mean_std('U_rec_calc_J')
            u_abs_calc_mean, u_abs_calc_std = _mean_std('U_abs_calc_J')
            u_diss_calc_mean, u_diss_calc_std = _mean_std('U_diss_calc_J')
            u_abs_calc_minus_ours_mean, u_abs_calc_minus_ours_std = _mean_std('U_abs_calc_minus_ours_J')
            u_diss_calc_minus_ours_mean, u_diss_calc_minus_ours_std = _mean_std('U_diss_calc_minus_ours_J')

            energy_summary[float(energy_J)] = {
                'n_tests': int(len(metrics_list)),
                'U_peak_J_mean': u_peak_mean,
                'U_peak_J_std': u_peak_std,
                'U_post_peak_J_mean': u_post_peak_mean,
                'U_post_peak_J_std': u_post_peak_std,
                'U_abs_total_J_mean': u_abs_total_mean,
                'U_abs_total_J_std': u_abs_total_std,
                'U_abs_J_mean': u_abs_mean,
                'U_abs_J_std': u_abs_std,
                'U_rec_J_mean': u_rec_mean,
                'U_rec_J_std': u_rec_std,
                'U_diss_J_mean': u_diss_mean,
                'U_diss_J_std': u_diss_std,
                'eta_mean': eta_mean,
                'eta_std': eta_std,
                'SEA_abs_J_g_mean': sea_abs_mean,
                'SEA_abs_J_g_std': sea_abs_std,
                'delta_res_mm_mean': delta_res_mean,
                'delta_res_mm_std': delta_res_std,
                'delta_contact_end_mm_mean': delta_contact_end_mean,
                'delta_contact_end_mm_std': delta_contact_end_std,
                'rebound_magnitude_mm_mean': rebound_mag_mean,
                'rebound_magnitude_mm_std': rebound_mag_std,
                'overtravel_mean': overtravel_mean,
                'overtravel_std': overtravel_std,
                'delta_overtravel_max_mm_mean': delta_overtravel_max_mean,
                'delta_overtravel_max_mm_std': delta_overtravel_max_std,
                'Ecalc_Fpeak_J_mean': ecalc_fpeak_mean,
                'Ecalc_Fpeak_J_std': ecalc_fpeak_std,
                'U_peak_calc_J_mean': u_peak_calc_mean,
                'U_peak_calc_J_std': u_peak_calc_std,
                'U_post_peak_calc_J_mean': u_post_peak_calc_mean,
                'U_post_peak_calc_J_std': u_post_peak_calc_std,
                'U_abs_total_calc_J_mean': u_abs_total_calc_mean,
                'U_abs_total_calc_J_std': u_abs_total_calc_std,
                'U_rec_calc_J_mean': u_rec_calc_mean,
                'U_rec_calc_J_std': u_rec_calc_std,
                'U_abs_calc_J_mean': u_abs_calc_mean,
                'U_abs_calc_J_std': u_abs_calc_std,
                'U_diss_calc_J_mean': u_diss_calc_mean,
                'U_diss_calc_J_std': u_diss_calc_std,
                'U_abs_calc_minus_ours_J_mean': u_abs_calc_minus_ours_mean,
                'U_abs_calc_minus_ours_J_std': u_abs_calc_minus_ours_std,
                'U_diss_calc_minus_ours_J_mean': u_diss_calc_minus_ours_mean,
                'U_diss_calc_minus_ours_J_std': u_diss_calc_minus_ours_std,
            }

            u_peak_means.append(u_peak_mean)
            u_peak_stds.append(u_peak_std)
            u_post_peak_means.append(u_post_peak_mean)
            u_post_peak_stds.append(u_post_peak_std)
            u_abs_total_means.append(u_abs_total_mean)
            u_abs_total_stds.append(u_abs_total_std)
            u_abs_means.append(u_abs_mean)
            u_abs_stds.append(u_abs_std)
            u_rec_means.append(u_rec_mean)
            u_rec_stds.append(u_rec_std)
            u_diss_means.append(u_diss_mean)
            u_diss_stds.append(u_diss_std)
            eta_means.append(eta_mean)
            eta_stds.append(eta_std)
            sea_abs_means.append(sea_abs_mean)
            sea_abs_stds.append(sea_abs_std)
            delta_res_means.append(delta_res_mean)
            delta_res_stds.append(delta_res_std)
            delta_contact_end_means.append(delta_contact_end_mean)
            delta_contact_end_stds.append(delta_contact_end_std)
            rebound_mag_means.append(rebound_mag_mean)
            rebound_mag_stds.append(rebound_mag_std)
            overtravel_means.append(overtravel_mean)
            overtravel_stds.append(overtravel_std)
            delta_overtravel_max_means.append(delta_overtravel_max_mean)
            delta_overtravel_max_stds.append(delta_overtravel_max_std)
            ecalc_fpeak_means.append(ecalc_fpeak_mean)
            ecalc_fpeak_stds.append(ecalc_fpeak_std)
            u_peak_calc_means.append(u_peak_calc_mean)
            u_peak_calc_stds.append(u_peak_calc_std)
            u_post_peak_calc_means.append(u_post_peak_calc_mean)
            u_post_peak_calc_stds.append(u_post_peak_calc_std)
            u_abs_total_calc_means.append(u_abs_total_calc_mean)
            u_abs_total_calc_stds.append(u_abs_total_calc_std)
            u_rec_calc_means.append(u_rec_calc_mean)
            u_rec_calc_stds.append(u_rec_calc_std)
            u_abs_calc_means.append(u_abs_calc_mean)
            u_abs_calc_stds.append(u_abs_calc_std)
            u_diss_calc_means.append(u_diss_calc_mean)
            u_diss_calc_stds.append(u_diss_calc_std)
            u_abs_calc_minus_ours_means.append(u_abs_calc_minus_ours_mean)
            u_abs_calc_minus_ours_stds.append(u_abs_calc_minus_ours_std)
            u_diss_calc_minus_ours_means.append(u_diss_calc_minus_ours_mean)
            u_diss_calc_minus_ours_stds.append(u_diss_calc_minus_ours_std)
            n_reps.append(int(len(metrics_list)))

        per_sample[sample_type] = {
            'energies_J': energies,
            'by_energy': energy_summary,
        }

        consolidated_for_metadata[sample_type] = {
            'impact_energy_J': energies,
            'n_tests': n_reps,
            'U_peak_J_mean': u_peak_means,
            'U_peak_J_std': u_peak_stds,
            'U_post_peak_J_mean': u_post_peak_means,
            'U_post_peak_J_std': u_post_peak_stds,
            'U_abs_total_J_mean': u_abs_total_means,
            'U_abs_total_J_std': u_abs_total_stds,
            'U_abs_J_mean': u_abs_means,
            'U_abs_J_std': u_abs_stds,
            'U_rec_J_mean': u_rec_means,
            'U_rec_J_std': u_rec_stds,
            'U_diss_J_mean': u_diss_means,
            'U_diss_J_std': u_diss_stds,
            'eta_mean': eta_means,
            'eta_std': eta_stds,
            'SEA_abs_J_g_mean': sea_abs_means,
            'SEA_abs_J_g_std': sea_abs_stds,
            'delta_res_mm_mean': delta_res_means,
            'delta_res_mm_std': delta_res_stds,
            'delta_contact_end_mm_mean': delta_contact_end_means,
            'delta_contact_end_mm_std': delta_contact_end_stds,
            'rebound_magnitude_mm_mean': rebound_mag_means,
            'rebound_magnitude_mm_std': rebound_mag_stds,
            'overtravel_mean': overtravel_means,
            'overtravel_std': overtravel_stds,
            'delta_overtravel_max_mm_mean': delta_overtravel_max_means,
            'delta_overtravel_max_mm_std': delta_overtravel_max_stds,
            'Ecalc_Fpeak_J_mean': ecalc_fpeak_means,
            'Ecalc_Fpeak_J_std': ecalc_fpeak_stds,
            'U_peak_calc_J_mean': u_peak_calc_means,
            'U_peak_calc_J_std': u_peak_calc_stds,
            'U_post_peak_calc_J_mean': u_post_peak_calc_means,
            'U_post_peak_calc_J_std': u_post_peak_calc_stds,
            'U_abs_total_calc_J_mean': u_abs_total_calc_means,
            'U_abs_total_calc_J_std': u_abs_total_calc_stds,
            'U_rec_calc_J_mean': u_rec_calc_means,
            'U_rec_calc_J_std': u_rec_calc_stds,
            'U_abs_calc_J_mean': u_abs_calc_means,
            'U_abs_calc_J_std': u_abs_calc_stds,
            'U_diss_calc_J_mean': u_diss_calc_means,
            'U_diss_calc_J_std': u_diss_calc_stds,
            'U_abs_calc_minus_ours_J_mean': u_abs_calc_minus_ours_means,
            'U_abs_calc_minus_ours_J_std': u_abs_calc_minus_ours_stds,
            'U_diss_calc_minus_ours_J_mean': u_diss_calc_minus_ours_means,
            'U_diss_calc_minus_ours_J_std': u_diss_calc_minus_ours_stds,
        }

    # Save results.json
    results_to_save = {
        'status': 'ok',
        'analysis': 'impact.energy',
        'impact-energy': per_sample,
    }
    results_path = save_analysis_results(
        results_dict=results_to_save,
        output_folder=output_paths['analysis'],
        filename='results.json',
        backup=False,
        verbose=verbose,
    )

    # Consolidate into sample_metadata.json under a single property
    if consolidated_for_metadata:
        AddSampleMetadataProperty(
            sample_metadata_path,
            'impact-energy',
            consolidated_for_metadata,
            overwrite=True,
        )

    if verbose:
        print(f"✓ Impact energy metrics saved: {results_path}")
        if consolidated_for_metadata:
            print(f"✓ sample_metadata.json updated with property: 'impact-energy'")

    # =====================================================================
    # Plotting
    # =====================================================================

    plots_created: List[str] = []
    if not no_plots and consolidated_for_metadata:
        plots_created = _generate_plots(
            config_path=config_path,
            sample_metadata_path=sample_metadata_path,
            output_paths=output_paths,
            consolidated_for_metadata=consolidated_for_metadata,
            grouped=grouped,
            sample_types=sample_types,
            anchor_params=anchor_params,
            anchors_by_file=anchors_by_file,
            verbose=verbose,
        )

    return {
        'status': 'ok',
        'results_path': str(results_path),
        'plots': plots_created,
        'n_sample_types': len(per_sample),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Impact: Energy Dissipation Metrics',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--no-plots', action='store_true')

    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    run_energy_dissipation_analysis(config_path, verbose=args.verbose, no_plots=args.no_plots)
