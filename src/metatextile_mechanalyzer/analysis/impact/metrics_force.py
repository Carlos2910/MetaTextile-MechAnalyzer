from __future__ import annotations

from typing import Dict

import numpy as np

from metatextile_mechanalyzer.analysis.impact.types import ImpactTestData
from metatextile_mechanalyzer.analysis.utils.impact_utils import compute_u_abs_total_j


def compute_force_and_efficiency_metrics(test: ImpactTestData) -> Dict[str, float]:
    """Compute PBAM report section §2 metrics for a single impact test."""

    if test.anchors is None:
        raise ValueError('Impact anchors missing')

    d = test.displacement_mm
    f = test.force_n_normalized
    a = test.anchors

    idx_f_peak = int(max(0, min(a.idx_f_peak, d.size - 1)))
    idx_delta_max = int(max(0, min(a.idx_delta_max, d.size - 1)))

    delta_max_mm = float(d[idx_delta_max])
    delta_at_f_peak_mm = float(d[idx_f_peak])

    f_peak = float(f[idx_f_peak])

    u_abs_total_j = compute_u_abs_total_j(d, f, idx_delta_max=idx_delta_max)

    # F_avg = U_abs_total / delta_max (convert delta_max to meters)
    f_avg = float('nan')
    if np.isfinite(u_abs_total_j) and np.isfinite(delta_max_mm) and abs(delta_max_mm) > 1e-12:
        f_avg = float(u_abs_total_j / (delta_max_mm / 1000.0))

    dle = float('nan')
    if np.isfinite(f_avg) and np.isfinite(f_peak) and abs(f_peak) > 1e-12:
        dle = float(f_avg / f_peak)

    phi = float('nan')
    if np.isfinite(delta_at_f_peak_mm) and abs(delta_at_f_peak_mm) > 1e-12 and np.isfinite(delta_max_mm):
        phi = float((delta_max_mm - delta_at_f_peak_mm) / delta_at_f_peak_mm)

    return {
        'delta_max_mm': delta_max_mm,
        'delta_at_f_peak_mm': delta_at_f_peak_mm,
        'F_peak_N_normalized': float(f_peak),
        'U_abs_total_J': float(u_abs_total_j),
        'F_avg_N_normalized': float(f_avg),
        'DLE': float(dle),
        'phi': float(phi),
    }
