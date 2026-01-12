"""Impact Kinematic and Rebound Metrics.

Implements metrics from section "3. Kinematic and Rebound Metrics" of:
"Impact Analysis Metrics Report: PBAM A.md".

Computed per test:
- delta_max (at idx_delta_max)
- delta_res (at idx_f_first0)
- delta_reb (|delta(idx_sep) - delta(idx_delta_max)| if rebound else 0)
- v_impact (|Calculated velocity| at contact-onset index)
- v_reb (|min Calculated velocity| between idx_contact_end and idx_sep)
- e_energy = sqrt(U_rec / U_abs_total)
- e_vel = |v_reb| / |v_impact|
- J_total (Calculated impulse at idx_contact_end)

Persistence:
- Saves results.json under the impact/kinematic output folder
- Consolidates arrays into sample_metadata.json under property "impact-kinematics"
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
from metatextile_mechanalyzer.analysis.impact.metrics_kinematics import compute_kinematic_and_rebound_metrics
from metatextile_mechanalyzer.analysis.utils.plot_utils import annotate_bar_values


def run_kinematic_analysis(
    config_path: Path,
    *,
    verbose: bool = False,
    no_plots: bool = False,
) -> dict:
    """Compute Kinematic and Rebound metrics for Impact tests."""

    if config_path.is_dir():
        config_path = config_path / 'analysis_config.json'

    config = load_json(config_path)
    # Use a dedicated section if present, else fall back to impact_energy
    # so force/kinematic analyses share the same stability-band defaults.
    impact_cfg = (config.get('impact_kinematic', None) or config.get('impact_energy', {}) or {})

    # Reuse the same stability-band concept; keeps idx_f_first0 behavior consistent.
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

    output_paths = get_analysis_output_folder(config_path, category='impact', analysis_name='kinematic')

    per_sample: Dict[str, Dict] = {}
    consolidated_for_metadata: Dict[str, Dict] = {}

    sample_types_in_order = GetSampleTypes(config_path)
    sample_types = [s for s in sample_types_in_order if s in grouped]

    # Keep per-test objects for diagnostics
    tests_for_diagnostics: Dict[str, Dict[float, List]] = {}

    for sample_type in sample_types:
        by_energy = grouped[sample_type]
        energies = list(by_energy.keys())
        tests_for_diagnostics[sample_type] = {}

        energy_summary: Dict[float, Dict] = {}

        delta_max_means: List[float] = []
        delta_max_stds: List[float] = []
        delta_res_means: List[float] = []
        delta_res_stds: List[float] = []
        delta_reb_means: List[float] = []
        delta_reb_stds: List[float] = []
        v_impact_means: List[float] = []
        v_impact_stds: List[float] = []
        v_reb_means: List[float] = []
        v_reb_stds: List[float] = []
        e_energy_means: List[float] = []
        e_energy_stds: List[float] = []
        e_vel_means: List[float] = []
        e_vel_stds: List[float] = []
        j_total_means: List[float] = []
        j_total_stds: List[float] = []
        n_reps: List[int] = []

        for energy_j in energies:
            raw_tests = by_energy[energy_j]
            metrics_list: List[Dict[str, float]] = []
            built_tests: List = []

            for file_path, df, test_id in raw_tests:
                try:
                    test = build_impact_test_data(
                        df,
                        file_path=file_path,
                        test_id=test_id,
                        anchor_params=anchor_params,
                    )
                    built_tests.append(test)
                    metrics_list.append(compute_kinematic_and_rebound_metrics(test))
                except Exception as e:
                    if verbose:
                        print(f"Warning: skipping {file_path.name}: {e}")

            if not metrics_list:
                continue

            tests_for_diagnostics[sample_type][float(energy_j)] = built_tests

            def _mean_std(key: str) -> Tuple[float, float]:
                arr = np.array([m.get(key, float('nan')) for m in metrics_list], dtype=float)
                if not np.any(np.isfinite(arr)):
                    return float('nan'), float('nan')
                mean = float(np.nanmean(arr))
                std = float(np.nanstd(arr, ddof=1)) if arr.size > 1 else 0.0
                return mean, std

            delta_max_mean, delta_max_std = _mean_std('delta_max_mm')
            delta_res_mean, delta_res_std = _mean_std('delta_res_mm')
            delta_reb_mean, delta_reb_std = _mean_std('delta_reb_mm')
            v_impact_mean, v_impact_std = _mean_std('v_impact_m_s')
            v_reb_mean, v_reb_std = _mean_std('v_reb_m_s')
            e_energy_mean, e_energy_std = _mean_std('e_energy')
            e_vel_mean, e_vel_std = _mean_std('e_vel')
            j_total_mean, j_total_std = _mean_std('J_total_Ns')

            energy_summary[float(energy_j)] = {
                'n_tests': int(len(metrics_list)),
                'delta_max_mm_mean': delta_max_mean,
                'delta_max_mm_std': delta_max_std,
                'delta_res_mm_mean': delta_res_mean,
                'delta_res_mm_std': delta_res_std,
                'delta_reb_mm_mean': delta_reb_mean,
                'delta_reb_mm_std': delta_reb_std,
                'v_impact_m_s_mean': v_impact_mean,
                'v_impact_m_s_std': v_impact_std,
                'v_reb_m_s_mean': v_reb_mean,
                'v_reb_m_s_std': v_reb_std,
                'e_energy_mean': e_energy_mean,
                'e_energy_std': e_energy_std,
                'e_vel_mean': e_vel_mean,
                'e_vel_std': e_vel_std,
                'J_total_Ns_mean': j_total_mean,
                'J_total_Ns_std': j_total_std,
            }

            delta_max_means.append(delta_max_mean)
            delta_max_stds.append(delta_max_std)
            delta_res_means.append(delta_res_mean)
            delta_res_stds.append(delta_res_std)
            delta_reb_means.append(delta_reb_mean)
            delta_reb_stds.append(delta_reb_std)
            v_impact_means.append(v_impact_mean)
            v_impact_stds.append(v_impact_std)
            v_reb_means.append(v_reb_mean)
            v_reb_stds.append(v_reb_std)
            e_energy_means.append(e_energy_mean)
            e_energy_stds.append(e_energy_std)
            e_vel_means.append(e_vel_mean)
            e_vel_stds.append(e_vel_std)
            j_total_means.append(j_total_mean)
            j_total_stds.append(j_total_std)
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
            'delta_res_mm_mean': delta_res_means,
            'delta_res_mm_std': delta_res_stds,
            'delta_reb_mm_mean': delta_reb_means,
            'delta_reb_mm_std': delta_reb_stds,
            'v_impact_m_s_mean': v_impact_means,
            'v_impact_m_s_std': v_impact_stds,
            'v_reb_m_s_mean': v_reb_means,
            'v_reb_m_s_std': v_reb_stds,
            'e_energy_mean': e_energy_means,
            'e_energy_std': e_energy_stds,
            'e_vel_mean': e_vel_means,
            'e_vel_std': e_vel_stds,
            'J_total_Ns_mean': j_total_means,
            'J_total_Ns_std': j_total_stds,
        }

    results_to_save = {
        'status': 'ok',
        'analysis': 'impact.kinematic',
        'impact-kinematics': per_sample,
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
            'impact-kinematics',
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
            ('delta_max_mm', 'Maximum Crush Displacement, $\\delta_{max}$ (mm)', 'impact_kin_delta_max'),
            ('delta_res_mm', 'Residual Displacement, $\\delta_{res}$ (mm)', 'impact_kin_delta_res'),
            ('delta_reb_mm', 'Rebound Distance, $\\delta_{reb}$ (mm)', 'impact_kin_delta_reb'),
            ('v_impact_m_s', 'Impact Velocity, $v_{impact}$ (m/s)', 'impact_kin_v_impact'),
            ('v_reb_m_s', 'Rebound Velocity, $v_{reb}$ (m/s)', 'impact_kin_v_reb'),
            ('e_energy', 'Coefficient of Restitution (energy), $e$ (-)', 'impact_kin_e_energy'),
            ('e_vel', 'Dynamic Coefficient of Restitution, $e$ (-)', 'impact_kin_e_vel'),
            ('J_total_Ns', 'Maximum Impact Impulse, $J_{total}$ (Ns)', 'impact_kin_J_total'),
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

        # -------------------------------------------------------------
        # Per-test diagnostics: force/velocity/impulse vs index
        # -------------------------------------------------------------
        for sample_type in sample_types:
            for energy_j, tests in tests_for_diagnostics.get(sample_type, {}).items():
                for test in tests:
                    try:
                        if test.anchors is None:
                            continue
                        d = test.displacement_mm
                        f = test.force_n_normalized
                        vel = test.velocity_calc_m_s
                        imp = test.impulse_calc_ns
                        if vel is None or imp is None:
                            continue
                        if vel.size != d.size or imp.size != d.size:
                            continue

                        metrics = compute_kinematic_and_rebound_metrics(test)
                        idx_contact = int(max(0, min(int(metrics.get('idx_contact', 0.0)), d.size - 1)))

                        a = test.anchors
                        idx_f_peak = int(max(0, min(a.idx_f_peak, d.size - 1)))
                        idx_delta_max = int(max(0, min(a.idx_delta_max, d.size - 1)))
                        idx_f_first0 = int(max(0, min(a.idx_f_first0, d.size - 1)))
                        idx_sep = int(max(0, min(a.idx_sep, d.size - 1)))
                        idx_contact_end = int(max(0, min(getattr(a, 'idx_contact_end', idx_sep), d.size - 1)))
                        if idx_sep < idx_delta_max:
                            idx_sep = idx_delta_max
                        if idx_contact_end < idx_delta_max:
                            idx_contact_end = idx_delta_max
                        if idx_contact_end > idx_sep:
                            idx_contact_end = idx_sep

                        x = np.arange(d.size, dtype=int)

                        fig, (ax_f, ax_v, ax_j) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
                        ax_f.plot(x, f, linewidth=1.7)
                        ax_v.plot(x, vel, linewidth=1.7)
                        ax_j.plot(x, imp, linewidth=1.7)

                        for ax in (ax_f, ax_v, ax_j):
                            ax.axvline(
                                idx_contact,
                                color='C3',
                                linestyle='-',
                                linewidth=2.0,
                                alpha=0.7,
                                label='idx_contact_start',
                            )
                            ax.axvline(idx_f_peak, color='C0', linestyle='--', linewidth=2.0, alpha=0.7, label='idx_f_peak')
                            ax.axvline(idx_delta_max, color='C2', linestyle='-.', linewidth=2.0, alpha=0.7, label='idx_delta_max')
                            ax.axvline(idx_f_first0, color='C1', linestyle=':', linewidth=2.2, alpha=0.7, label='idx_f_first0')
                            ax.axvline(idx_contact_end, color='C5', linestyle=(0, (5, 2)), linewidth=2.2, alpha=0.75, label='idx_contact_end')
                            ax.axvline(idx_sep, color='C4', linestyle='-', linewidth=2.2, alpha=0.7, label='idx_sep')
                            ax.grid(True, alpha=0.25, linestyle='--')

                        ax_f.set_ylabel('Force (N)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
                        ax_v.set_ylabel('Velocity (m/s)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
                        ax_j.set_ylabel('Impulse (Ns)', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])
                        ax_j.set_xlabel('Sample index', fontsize=plot_style['label_size'], fontfamily=plot_style['font_family'])

                        # Deduplicate legend entries
                        handles, labels = ax_f.get_legend_handles_labels()
                        seen = set()
                        uniq_h, uniq_l = [], []
                        for h, l in zip(handles, labels):
                            if l in seen:
                                continue
                            seen.add(l)
                            uniq_h.append(h)
                            uniq_l.append(l)
                        ax_f.legend(uniq_h, uniq_l, loc='best', fontsize=max(8, plot_style['legend_size'] - 1), framealpha=0.9)

                        fig.suptitle(
                            f'Impact Kinematic Diagnostic: {test.file_path.name}\n{sample_type} @ {energy_j:g}J',
                            fontsize=plot_style['title_size'],
                            fontfamily=plot_style['font_family'],
                        )
                        plt.tight_layout()

                        save_figure(
                            fig,
                            output_paths['diagnostic_plots'],
                            filename=f'impact_diag_kin_{test.file_path.stem}',
                            dpi=plot_style['diagnostic_dpi'],
                            format=plot_style['diagnostic_format'],
                        )
                        plt.close(fig)
                        plots_created.append(f'impact_diag_kin_{test.file_path.stem}.{plot_style["diagnostic_format"]}')
                    except Exception as e:
                        if verbose:
                            print(f"Warning: diagnostic plot skip {test.file_path.name}: {e}")

    return {
        'status': 'ok',
        'results_path': str(results_path),
        'plots': plots_created,
        'n_sample_types': len(per_sample),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Impact: Kinematic and Rebound Metrics',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--no-plots', action='store_true')

    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    run_kinematic_analysis(config_path, verbose=args.verbose or True, no_plots=args.no_plots)
