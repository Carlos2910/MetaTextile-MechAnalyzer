from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from metatextile_mechanalyzer.analysis.impact.types import ImpactTestData
from metatextile_mechanalyzer.analysis.utils.impact_utils import compute_u_abs_total_j, compute_u_rec_j


def compute_kinematic_and_rebound_metrics(test: ImpactTestData) -> Dict[str, float]:
    """Compute PBAM report section §3 metrics for a single impact test."""

    if test.anchors is None:
        raise ValueError('Impact anchors missing')

    d = test.displacement_mm
    f = test.force_n_normalized
    a = test.anchors

    idx_delta_max = int(max(0, min(a.idx_delta_max, d.size - 1)))
    idx_sep = int(max(0, min(a.idx_sep, d.size - 1)))
    idx_f_first0 = int(max(0, min(a.idx_f_first0, d.size - 1)))
    idx_contact_end = int(max(0, min(getattr(a, 'idx_contact_end', idx_sep), d.size - 1)))
    idx_contact_start = int(max(0, min(getattr(a, 'idx_contact_start', 0), d.size - 1)))

    # Ensure ordering for slices
    if idx_sep < idx_delta_max:
        idx_sep = idx_delta_max
    if idx_f_first0 < idx_delta_max:
        idx_f_first0 = idx_delta_max
    if idx_contact_end < idx_delta_max:
        idx_contact_end = idx_delta_max
    if idx_contact_end > idx_sep:
        idx_contact_end = idx_sep

    delta_max_mm = float(d[idx_delta_max])
    delta_res_mm = float(d[idx_f_first0])

    is_rebound = a.idx_delta_min is not None
    delta_reb_mm = 0.0
    if is_rebound:
        delta_reb_mm = float(abs(d[idx_sep] - d[idx_delta_max]))

    # v_impact and v_reb from instrument velocity
    v_impact_m_s = float('nan')
    v_reb_m_s = float('nan')
    idx_contact = int(idx_contact_start)
    vel = test.velocity_calc_m_s
    if vel is not None and vel.size == d.size:
        idx_contact = int(max(0, min(idx_contact, vel.size - 1)))
        v_impact_m_s = float(abs(vel[idx_contact]))

        if is_rebound:
            # Use the post-contact window for rebound velocity so we avoid mixing
            # in-contact dynamics with free-flight rebound.
            seg_start = int(max(idx_contact_end, idx_delta_max))
            seg_start = int(max(0, min(seg_start, vel.size - 1)))
            seg = vel[seg_start : idx_sep + 1]
            if seg.size:
                v_reb_m_s = float(abs(np.nanmin(seg)))

    u_abs_total_j = compute_u_abs_total_j(d, f, idx_delta_max=idx_delta_max)
    u_rec_j = compute_u_rec_j(
        d,
        f,
        idx_delta_max=idx_delta_max,
        idx_contact_end=idx_contact_end,
        is_rebound=is_rebound,
    )

    e_energy = float('nan')
    if np.isfinite(u_abs_total_j) and u_abs_total_j > 0 and np.isfinite(u_rec_j) and u_rec_j > 0:
        # PBAM definition: e = sqrt(U_rec / U_abs_total)
        # U_rec is expected to be reported as a positive quantity.
        ratio = float(u_rec_j / u_abs_total_j)
        if np.isfinite(ratio) and ratio > 0:
            e_energy = float(np.sqrt(ratio))

    e_vel = float('nan')
    if np.isfinite(v_impact_m_s) and v_impact_m_s > 0 and np.isfinite(v_reb_m_s):
        e_vel = float(v_reb_m_s / v_impact_m_s)

    # Total impulse at end of contact
    j_total_ns = float('nan')
    imp = test.impulse_calc_ns
    if imp is not None and imp.size == d.size:
        base = float(imp[0]) if np.isfinite(imp[0]) else 0.0
        j_total_ns = float(imp[idx_contact_end] - base)

    return {
        'idx_contact': float(idx_contact),
        'delta_max_mm': delta_max_mm,
        'delta_res_mm': delta_res_mm,
        'delta_reb_mm': float(delta_reb_mm),
        'v_impact_m_s': float(v_impact_m_s),
        'v_reb_m_s': float(v_reb_m_s),
        'U_abs_total_J': float(u_abs_total_j),
        'U_rec_J': float(u_rec_j),
        'e_energy': float(e_energy),
        'e_vel': float(e_vel),
        'J_total_Ns': float(j_total_ns),
    }
