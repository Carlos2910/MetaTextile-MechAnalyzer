"""Impact Force and Structural transition and Efficiency Metrics.

Implements the metrics defined in section "2. Force and Structural transition and
Efficiency Metrics" of:
"Impact Analysis Metrics Report: PBAM A.md".

Computed per test:
- F_peak
- F_avg = U_abs_total / delta_max
- DLE = F_avg / F_peak
- Phi = (delta_max - delta_at_Fpeak) / delta_at_Fpeak

Persistence:
- Saves results.json under the impact/force_and_efficiency output folder
- Consolidates arrays into sample_metadata.json under property "impact-force"
"""

from __future__ import annotations

from pathlib import Path
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from metatextile_mechanalyzer.core.json_utils import load_json, save_analysis_results
from metatextile_mechanalyzer.core.sample_metadata import AddSampleMetadataProperty
from metatextile_mechanalyzer.core.sample_metadata import GetSampleTypeRepresentativeColor
from metatextile_mechanalyzer.analysis.utils.config_utils import GetData, GetSampleTypes, get_plot_style
from metatextile_mechanalyzer.analysis.utils.impact_utils import (
    ImpactAnchorDetectionParams,
    group_impact_data_by_energy,
    resolve_force_stability_band,
)
from metatextile_mechanalyzer.analysis.utils.output_utils import get_analysis_output_folder, save_figure
from metatextile_mechanalyzer.analysis.utils.plot_utils import combined_normalized_bar_plot_with_reference, create_comparative_XY_plot

from metatextile_mechanalyzer.analysis.impact.io import build_impact_test_data
from metatextile_mechanalyzer.analysis.impact.metrics_force import compute_force_and_efficiency_metrics
from metatextile_mechanalyzer.analysis.utils.plot_utils import annotate_bar_values


def run_force_and_efficiency_analysis(
    config_path: Path,
    *,
    verbose: bool = False,
    no_plots: bool = False,
) -> dict:
    """Compute Force and Structural transition and Efficiency metrics for Impact tests."""

    if config_path.is_dir():
        config_path = config_path / 'analysis_config.json'

    config = load_json(config_path)
    # Use a dedicated section if present, else fall back to impact_energy
    # so force/kinematic analyses share the same stability-band defaults.
    impact_cfg = (config.get('impact_force', None) or config.get('impact_energy', {}) or {})

    # Reuse the same stability-band concept; keeps anchor behavior consistent.
    anchor_params = ImpactAnchorDetectionParams(
        force_stability_band=resolve_force_stability_band(impact_cfg),
    )
    if verbose:
        print(f"force_stability_band: {anchor_params.force_stability_band} N normalized")

    sample_metadata_path = Path(config['sample_metadata_path'])
    if not sample_metadata_path.is_absolute():
        sample_metadata_path = (Path.cwd() / sample_metadata_path).resolve()

    impact_data_by_sample = GetData(config_path, 'Impact', organize_by_sample=True)
    grouped = group_impact_data_by_energy(impact_data_by_sample, strict=True)

    output_paths = get_analysis_output_folder(config_path, category='impact', analysis_name='force_and_efficiency')

    per_sample: Dict[str, Dict] = {}
    consolidated_for_metadata: Dict[str, Dict] = {}

    sample_types_in_order = GetSampleTypes(config_path)
    sample_types = [s for s in sample_types_in_order if s in grouped]

    for sample_type in sample_types:
        by_energy = grouped[sample_type]
        energies = list(by_energy.keys())

        energy_summary: Dict[float, Dict] = {}
        f_peak_means: List[float] = []
        f_peak_stds: List[float] = []
        f_avg_means: List[float] = []
        f_avg_stds: List[float] = []
        dle_means: List[float] = []
        dle_stds: List[float] = []
        phi_means: List[float] = []
        phi_stds: List[float] = []
        delta_max_means: List[float] = []
        delta_max_stds: List[float] = []
        n_reps: List[int] = []

        for energy_j in energies:
            tests = by_energy[energy_j]
            metrics_list: List[Dict[str, float]] = []
            for file_path, df, test_id in tests:
                try:
                    test = build_impact_test_data(
                        df,
                        file_path=file_path,
                        test_id=test_id,
                        anchor_params=anchor_params,
                    )
                    metrics_list.append(compute_force_and_efficiency_metrics(test))
                except Exception as e:
                    if verbose:
                        print(f"Warning: skipping {file_path.name}: {e}")

            if not metrics_list:
                continue

            def _mean_std(key: str) -> Tuple[float, float]:
                arr = np.array([m.get(key, float('nan')) for m in metrics_list], dtype=float)
                if not np.any(np.isfinite(arr)):
                    return float('nan'), float('nan')
                mean = float(np.nanmean(arr))
                std = float(np.nanstd(arr, ddof=1)) if arr.size > 1 else 0.0
                return mean, std

            delta_max_mean, delta_max_std = _mean_std('delta_max_mm')
            f_peak_mean, f_peak_std = _mean_std('F_peak_N_normalized')
            f_avg_mean, f_avg_std = _mean_std('F_avg_N_normalized')
            dle_mean, dle_std = _mean_std('DLE')
            phi_mean, phi_std = _mean_std('phi')

            energy_summary[float(energy_j)] = {
                'n_tests': int(len(metrics_list)),
                'delta_max_mm_mean': delta_max_mean,
                'delta_max_mm_std': delta_max_std,
                'F_peak_N_normalized_mean': f_peak_mean,
                'F_peak_N_normalized_std': f_peak_std,
                'F_avg_N_normalized_mean': f_avg_mean,
                'F_avg_N_normalized_std': f_avg_std,
                'DLE_mean': dle_mean,
                'DLE_std': dle_std,
                'phi_mean': phi_mean,
                'phi_std': phi_std,
            }

            delta_max_means.append(delta_max_mean)
            delta_max_stds.append(delta_max_std)
            f_peak_means.append(f_peak_mean)
            f_peak_stds.append(f_peak_std)
            f_avg_means.append(f_avg_mean)
            f_avg_stds.append(f_avg_std)
            dle_means.append(dle_mean)
            dle_stds.append(dle_std)
            phi_means.append(phi_mean)
            phi_stds.append(phi_std)
            n_reps.append(int(len(metrics_list)))

        per_sample[sample_type] = {
            'energies_J': energies,
            'by_energy': energy_summary,
        }

        consolidated_for_metadata[sample_type] = {
            'impact_energy_J': energies,
            'n_tests': n_reps,
            'delta_max_mm_mean': delta_max_means,
            'delta_max_mm_std': delta_max_stds,
            'F_peak_N_normalized_mean': f_peak_means,
            'F_peak_N_normalized_std': f_peak_stds,
            'F_avg_N_normalized_mean': f_avg_means,
            'F_avg_N_normalized_std': f_avg_stds,
            'DLE_mean': dle_means,
            'DLE_std': dle_stds,
            'phi_mean': phi_means,
            'phi_std': phi_stds,
        }

    results_to_save = {
        'status': 'ok',
        'analysis': 'impact.force_and_efficiency',
        'impact-force': per_sample,
    }
    results_path = save_analysis_results(
        results_dict=results_to_save,
        output_folder=output_paths['analysis'],
        filename='results.json',
        backup=False,
        verbose=verbose,
    )

    if consolidated_for_metadata:
        AddSampleMetadataProperty(
            sample_metadata_path,
            'impact-force',
            consolidated_for_metadata,
            overwrite=True,
        )

    plots_created: List[str] = []
    if not no_plots and consolidated_for_metadata:
        plot_style = get_plot_style(config_path)

        sample_colors: Dict[str, str] = {}
        for st in sample_types:
            sample_colors[st] = GetSampleTypeRepresentativeColor(sample_metadata_path, st)

        energies_union = sorted(
            {float(e) for st in sample_types for e in consolidated_for_metadata.get(st, {}).get('impact_energy_J', [])}
        )
        x_labels = [f"{e:g}J" for e in energies_union]

        def _align(series_energies: List[float], series_values: List[float]) -> np.ndarray:
            energy_to_value = {float(e): float(v) for e, v in zip(series_energies, series_values)}
            return np.array([energy_to_value.get(float(e), np.nan) for e in energies_union], dtype=float)

        metric_specs = [
            ('F_peak_N_normalized', 'Peak Impact Force, $F_{peak}$ (N normalized)', 'impact_force_F_peak'),
            ('F_avg_N_normalized', 'Average Force, $F_{avg}$ (N normalized)', 'impact_force_F_avg'),
            ('DLE', 'Dynamic Load Efficiency, $DLE$ (-)', 'impact_force_DLE'),
            ('phi', 'Densification Ratio, $\\Phi$ (-)', 'impact_force_phi'),
        ]

        for key, ylabel, stem in metric_specs:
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
            annotate_bar_values(fig_bar, plot_style=plot_style)
            save_figure(
                fig_bar,
                output_paths['plots'],
                filename=f'{stem}_bar',
                dpi=plot_style['dpi'],
                format=plot_style['format'],
            )
            plt.close(fig_bar)
            plots_created.append(f'{stem}_bar.{plot_style["format"]}')

            x_dict = {st: np.array(consolidated_for_metadata[st]['impact_energy_J'], dtype=float) for st in sample_types}
            y_dict = {st: np.array(consolidated_for_metadata[st][f'{key}_mean'], dtype=float) for st in sample_types}
            y_std_dict = {st: np.array(consolidated_for_metadata[st][f'{key}_std'], dtype=float) for st in sample_types}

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

    return {
        'status': 'ok',
        'results_path': str(results_path),
        'plots': plots_created,
        'n_sample_types': len(per_sample),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Impact: Force and Structural Efficiency Metrics',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--no-plots', action='store_true')

    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    run_force_and_efficiency_analysis(config_path, verbose=args.verbose or True, no_plots=args.no_plots)
