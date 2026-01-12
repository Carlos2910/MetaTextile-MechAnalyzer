"""Impact-specific parsing and grouping helpers.

Phase 2 Impact analyses load raw test DataFrames via `GetData(config, "Impact")`,
which returns {sample_type: [(path, df), ...]}.

Impact tests are additionally parameterized by impact energy (J) and may have
multiple replicates per energy. This module provides a thin grouping layer:

{sample_type: {energy_J: [(path, df), ...]}}

The same grouping is reused across impact energy, force/efficiency, and
kinematic analyses.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from metatextile_mechanalyzer.analysis.utils.energy_utils import compute_cumulative_energy_from_force_displacement


_IMPACT_ENERGY_RE = re.compile(r"-(?P<energy>\d+(?:\.\d+)?)J-#(?P<rep>\d+)")


@dataclass(frozen=True)
class ImpactTestId:
    energy_J: float
    replicate: Optional[int] = None


def parse_impact_test_id_from_filename(filename: str) -> Optional[ImpactTestId]:
    """Parse Impact energy (J) and replicate id from a CSV filename.

    Expected token pattern: `-<energy>J-#<rep>`
    Example: `AW6-4x4_100-16J-#1-...csv`.

    Returns None when the pattern is not found.
    """
    match = _IMPACT_ENERGY_RE.search(filename)
    if match is None:
        return None

    energy_J = float(match.group("energy"))
    replicate = int(match.group("rep"))
    return ImpactTestId(energy_J=energy_J, replicate=replicate)


def group_impact_data_by_energy(
    impact_data_by_sample: Dict[str, List[Tuple[Path, pd.DataFrame]]],
    *,
    strict: bool = True,
) -> Dict[str, Dict[float, List[Tuple[Path, pd.DataFrame, ImpactTestId]]]]:
    """Group `GetData(..., "Impact")` output by energy.

    Parameters
    ----------
    strict:
        If True, raise when a file is missing the `-<energy>J-#<rep>` token.
        If False, silently skip unparseable files.

    Returns
    -------
    grouped:
        {sample_type: {energy_J: [(path, df, test_id), ...]}}
    """
    grouped: Dict[str, Dict[float, List[Tuple[Path, pd.DataFrame, ImpactTestId]]]] = {}

    for sample_type, tests in impact_data_by_sample.items():
        by_energy: Dict[float, List[Tuple[Path, pd.DataFrame, ImpactTestId]]] = defaultdict(list)

        for file_path, df in tests:
            test_id = parse_impact_test_id_from_filename(file_path.name)
            if test_id is None:
                if strict:
                    raise ValueError(
                        f"Impact filename missing energy token '-<E>J-#<N>': {file_path.name}"
                    )
                continue
            by_energy[test_id.energy_J].append((file_path, df, test_id))

        # Sort energies ascending for stable downstream plots/arrays
        grouped[sample_type] = {energy: by_energy[energy] for energy in sorted(by_energy.keys())}

    return grouped


# ============================================================================
# Force–Displacement Anchor Detection (shared across Phase 2 Impact modules)
# ============================================================================


@dataclass(frozen=True)
class ImpactAnchorDetectionParams:
    """Parameters for extracting physically meaningful anchor points."""

    force_moving_avg_window: int = 30
    force_stable_samples: int = 100
    force_stability_band_default: float = 1.0
    force_stability_band: Optional[float] = None
    displacement_trend_samples: int = 10
    displacement_trend_negative_frac: float = 0.7

    # Used for baseline-corrected contact-end detection.
    # The baseline is estimated from the tail of the test after idx_f_first0.
    contact_baseline_tail_samples: int = 5000


@dataclass(frozen=True)
class ImpactAnchors:
    """Anchor indices and related flags from a single Impact F–δ trace."""

    idx_contact_start: int
    idx_f_peak: int
    idx_f_first0: int
    idx_overtravel_max: int
    overtravel: bool
    idx_delta_max: int
    idx_sep: int
    idx_delta_min: Optional[int]
    idx_contact_end: int
    force_stability_band: float
    max_force: float


# =========================================================================
# Shared energy segmentation helpers (keep consistent across Impact modules)
# =========================================================================


def compute_u_abs_total_j(
    displacement_mm: np.ndarray,
    force_n_normalized: np.ndarray,
    *,
    idx_delta_max: int,
    e_ours_j: Optional[np.ndarray] = None,
) -> float:
    """Total absorbed energy up to idx_delta_max.

    Computed from the signed cumulative integral $\\int F d\\delta$ (N*mm),
    converted to joules.

    If `e_ours_j` is provided, it is assumed to be the full cumulative work
    curve in joules for (displacement_mm, force_n_normalized).
    """

    d = np.asarray(displacement_mm, dtype=float)
    f = np.asarray(force_n_normalized, dtype=float)
    n = int(min(d.size, f.size))
    if n <= 1:
        return float('nan')

    d = d[:n]
    f = f[:n]

    i_max = int(max(0, min(int(idx_delta_max), n - 1)))

    e = e_ours_j
    if e is None:
        e = compute_cumulative_energy_from_force_displacement(d, f)
    else:
        e = np.asarray(e, dtype=float)[:n]

    if e.size == 0:
        return float('nan')

    e0 = float(e[0]) if np.isfinite(e[0]) else 0.0
    return float(e[i_max] - e0)


def compute_u_rec_j(
    displacement_mm: np.ndarray,
    force_n_normalized: np.ndarray,
    *,
    idx_delta_max: int,
    idx_contact_end: int,
    is_rebound: bool,
) -> float:
    """Recovered energy during rebound, integrated from idx_delta_max to idx_contact_end.

    This matches the convention used in `analysis/impact/energy.py`:
    integrate the rebound slice directly (in acquisition order) and report the
    absolute magnitude in joules.

    Returns 0.0 for non-rebound tests.
    """

    if not bool(is_rebound):
        return 0.0

    d = np.asarray(displacement_mm, dtype=float)
    f = np.asarray(force_n_normalized, dtype=float)
    n = int(min(d.size, f.size))
    if n <= 1:
        return 0.0

    i0 = int(max(0, min(int(idx_delta_max), n - 1)))
    i1 = int(max(0, min(int(idx_contact_end), n - 1)))
    i1 = int(max(i1, i0))

    seg_d = d[i0 : i1 + 1]
    seg_f = f[i0 : i1 + 1]
    if seg_d.size <= 1:
        return 0.0

    u_rec_arr = compute_cumulative_energy_from_force_displacement(seg_d, seg_f)
    return abs(float(u_rec_arr[-1])) if u_rec_arr.size else 0.0


def _find_contact_start_index(
    force: np.ndarray,
    *,
    max_force: float,
    window: int,
    sustain_samples: int = 8,
    frac_of_peak: float = 0.01,
    sigma_mult: float = 6.0,
) -> int:
    """Detect contact onset where force rises clearly above baseline.

    This is used for kinematic metrics (v_impact) and is intentionally kept
    lightweight and shared so downstream modules don't re-implement it.

        Heuristic (robust for low-energy + noisy pre-contact):
        - Smooth |force| with a trailing moving average.
        - Estimate a baseline + noise level from the *quietest* region before
            the peak force (not necessarily from the first samples).
        - Threshold is max(frac_of_peak * max_force, baseline + sigma_mult * MAD).
        - Return first index where smoothed |force| stays above threshold for
            `sustain_samples`.

    Returns 0 if no onset is detected.
    """

    f = np.asarray(force, dtype=float)
    n = int(f.size)
    if n == 0:
        return 0

    w = int(max(1, window))
    if n < w + 2:
        return 0

    # Use |force| for onset to avoid polarity issues.
    finite = np.isfinite(f)
    f_abs = np.abs(np.where(finite, f, 0.0))

    csum = np.cumsum(np.insert(f_abs, 0, 0.0))
    movavg = np.full(n, np.nan, dtype=float)
    movavg[w - 1 :] = (csum[w:] - csum[:-w]) / float(w)

    if not np.any(np.isfinite(movavg)):
        return 0

    # Find a baseline window from the quietest region before peak.
    idx_peak = int(np.nanargmax(f_abs)) if np.any(np.isfinite(f_abs)) else n - 1
    idx_peak = max(0, min(idx_peak, n - 1))
    pre = movavg[: idx_peak + 1]
    finite_pre = np.isfinite(pre)
    if not np.any(finite_pre):
        return 0

    baseline_center = int(np.nanargmin(np.where(finite_pre, pre, np.inf)))
    span = int(max(10, 5 * w))
    b0 = max(0, baseline_center - span)
    b1 = min(idx_peak + 1, baseline_center + span + 1)
    baseline_region = movavg[b0:b1]
    baseline_region = baseline_region[np.isfinite(baseline_region)]
    if baseline_region.size == 0:
        return 0

    baseline = float(np.nanmedian(baseline_region))
    mad = float(np.nanmedian(np.abs(baseline_region - baseline)))
    sigma = 1.4826 * mad

    thr = max(float(frac_of_peak) * float(max_force), baseline + float(sigma_mult) * sigma)

    # If the trace starts already well above threshold, treat onset as index 0.
    start_val = float(movavg[w - 1]) if np.isfinite(movavg[w - 1]) else float('nan')
    if np.isfinite(start_val) and start_val >= thr:
        return 0

    above = np.isfinite(movavg) & (movavg >= thr)
    s = int(max(1, sustain_samples))
    if n < s:
        return 0

    window_sum = np.convolve(above.astype(int), np.ones(s, dtype=int), mode='valid')
    hits = np.where(window_sum == s)[0]
    if hits.size == 0:
        return 0

    # Convert movavg index (window end) to signal onset index (window start).
    onset_movavg_idx = int(hits[0])
    onset = int(max(0, onset_movavg_idx - (w - 1)))
    return onset


def _estimate_baseline_sigma_from_quietest_pre_peak(
    signal: np.ndarray,
    *,
    idx_peak: int,
    window: int,
) -> Optional[tuple[float, float]]:
    """Estimate baseline + sigma from the quietest region before idx_peak."""

    n = int(signal.size)
    if n == 0:
        return None

    ip = int(max(0, min(idx_peak, n - 1)))
    pre = signal[: ip + 1]
    finite_pre = np.isfinite(pre)
    if not np.any(finite_pre):
        return None

    baseline_center = int(np.nanargmin(np.where(finite_pre, pre, np.inf)))
    w = int(max(1, window))
    span = int(max(10, 5 * w))
    b0 = max(0, baseline_center - span)
    b1 = min(ip + 1, baseline_center + span + 1)
    baseline_region = pre[b0:b1]
    baseline_region = baseline_region[np.isfinite(baseline_region)]
    if baseline_region.size == 0:
        return None

    baseline = float(np.nanmedian(baseline_region))
    mad = float(np.nanmedian(np.abs(baseline_region - baseline)))
    sigma = 1.4826 * mad
    return baseline, sigma


def _find_sustained_crossing_index(
    signal: np.ndarray,
    *,
    threshold: float,
    window: int,
    sustain_samples: int,
) -> Optional[int]:
    """First index where signal stays above threshold for sustain_samples."""

    n = int(signal.size)
    if n == 0:
        return None

    thr = float(threshold)
    w = int(max(1, window))
    s = int(max(1, sustain_samples))
    if n < s:
        return None

    # If the trace starts already well above threshold, treat onset as index 0.
    start_idx = max(0, w - 1)
    start_val = float(signal[start_idx]) if start_idx < n and np.isfinite(signal[start_idx]) else float('nan')
    if np.isfinite(start_val) and start_val >= thr:
        return 0

    above = np.isfinite(signal) & (signal >= thr)
    window_sum = np.convolve(above.astype(int), np.ones(s, dtype=int), mode='valid')
    hits = np.where(window_sum == s)[0]
    if hits.size == 0:
        return None

    onset_idx = int(hits[0])
    return int(max(0, onset_idx - (w - 1)))


def _find_contact_start_index_from_velocity(
    velocity: np.ndarray,
    *,
    idx_f_peak: int,
    window: int,
    sustain_samples: int,
    frac_of_peak: float,
    sigma_mult: float,
    min_abs_threshold: float = 1e-4,
) -> Optional[int]:
    """Detect contact onset from calculated velocity (|v| rising from baseline)."""

    v = np.asarray(velocity, dtype=float)
    n = int(v.size)
    if n == 0:
        return None

    w = int(max(1, window))
    if n < w + 2:
        return None

    v_abs = np.abs(np.where(np.isfinite(v), v, 0.0))
    vmax = float(np.nanmax(v_abs)) if np.any(np.isfinite(v_abs)) else 0.0
    if not np.isfinite(vmax) or vmax <= 0:
        return None

    csum = np.cumsum(np.insert(v_abs, 0, 0.0))
    movavg = np.full(n, np.nan, dtype=float)
    movavg[w - 1 :] = (csum[w:] - csum[:-w]) / float(w)

    est = _estimate_baseline_sigma_from_quietest_pre_peak(movavg, idx_peak=int(idx_f_peak), window=w)
    if est is None:
        return None
    baseline, sigma = est

    thr = max(
        float(min_abs_threshold),
        float(frac_of_peak) * float(vmax),
        float(baseline) + float(sigma_mult) * float(sigma),
    )

    return _find_sustained_crossing_index(movavg, threshold=thr, window=w, sustain_samples=int(sustain_samples))


def _find_contact_start_index_from_impulse(
    impulse: np.ndarray,
    *,
    idx_f_peak: int,
    window: int,
    sustain_samples: int,
    frac_of_peak: float,
    sigma_mult: float,
) -> Optional[int]:
    """Detect contact onset from calculated impulse (dJ/dt ~ force)."""

    j = np.asarray(impulse, dtype=float)
    n = int(j.size)
    if n == 0:
        return None

    w = int(max(1, window))
    if n < w + 2:
        return None

    # Use impulse increments as an integrated/noise-suppressed proxy for force.
    j_finite = np.where(np.isfinite(j), j, np.nan)
    if not np.any(np.isfinite(j_finite)):
        return None

    dj = np.diff(j_finite, prepend=j_finite[0])
    dj_abs = np.abs(np.where(np.isfinite(dj), dj, 0.0))
    dj_max = float(np.nanmax(dj_abs)) if np.any(np.isfinite(dj_abs)) else 0.0
    if not np.isfinite(dj_max) or dj_max <= 0:
        return None

    csum = np.cumsum(np.insert(dj_abs, 0, 0.0))
    movavg = np.full(n, np.nan, dtype=float)
    movavg[w - 1 :] = (csum[w:] - csum[:-w]) / float(w)

    est = _estimate_baseline_sigma_from_quietest_pre_peak(movavg, idx_peak=int(idx_f_peak), window=w)
    if est is None:
        return None
    baseline, sigma = est

    thr = max(
        float(frac_of_peak) * float(dj_max),
        float(baseline) + float(sigma_mult) * float(sigma),
    )

    return _find_sustained_crossing_index(movavg, threshold=thr, window=w, sustain_samples=int(sustain_samples))


def resolve_force_stability_band(impact_energy_cfg: dict) -> Optional[float]:
    """Resolve an absolute force stability band from config.

    Supported keys (in priority order):
    - impact_energy.force_stability_band
    - impact_energy.force_stability_band_N
    - impact_energy.separation_stability_band (legacy)

    Returns None if not provided or invalid.
    """
    if not isinstance(impact_energy_cfg, dict):
        return None

    raw = impact_energy_cfg.get(
        'force_stability_band',
        impact_energy_cfg.get('force_stability_band_N', impact_energy_cfg.get('separation_stability_band')),
    )
    if raw is None:
        return None

    try:
        value = float(raw)
    except Exception:
        return None

    if not np.isfinite(value) or value < 0:
        return None

    return value


def _find_force_first_nonpositive_index(
    force: np.ndarray,
    start_idx: int,
) -> int:
    """First index strictly after start_idx where force <= 0.

    If no such sample is found, returns the last index.
    """
    force = np.asarray(force, dtype=float)

    start = max(int(start_idx) + 1, 0)
    if start >= force.size:
        return force.size - 1

    for i in range(start, force.size):
        val = force[i]
        if np.isfinite(val) and val <= 0:
            return i

    return force.size - 1


def _find_force_first_stable_index(
    force: np.ndarray,
    start_idx: int,
    *,
    window: int,
    band: float,
    stable_samples: int,
) -> int:
    """First index after start_idx where a moving-average signal stays within ±band.

    Notes
    -----
    This is an optional alternative to `_find_force_first_nonpositive_index`.
    It is currently *not* used by `detect_impact_anchors` (excluded by design),
    but is kept as a standalone helper so the stability-window rationale can be
    easily enabled/disabled.

    If no stable window is found, returns the last index.
    """
    force = np.asarray(force, dtype=float)
    n = int(force.size)
    if n == 0:
        return 0

    w = int(window)
    if w < 1:
        w = 1
    stable_n = int(stable_samples)
    if stable_n < 1:
        stable_n = 1

    start = max(int(start_idx) + 1, 0)
    if start >= n:
        return n - 1

    # Trailing moving average (NaN until index w-1)
    movavg = np.full(n, np.nan, dtype=float)
    finite = np.isfinite(force)
    if np.any(finite):
        # Treat non-finite as 0 for the moving average accumulation, then mask
        x = np.where(finite, force, 0.0)
        csum = np.cumsum(np.insert(x, 0, 0.0))
        movavg[w - 1 :] = (csum[w:] - csum[:-w]) / float(w)
        movavg[~finite] = np.nan

    in_band = np.isfinite(movavg) & (np.abs(movavg) <= float(band))
    if start + stable_n > n:
        return n - 1

    # Find first run of `stable_n` consecutive True values.
    window_sum = np.convolve(in_band.astype(int), np.ones(stable_n, dtype=int), mode="valid")
    hits = np.where(window_sum == stable_n)[0]
    hits = hits[hits >= start]
    if hits.size == 0:
        return n - 1
    return int(hits[0])


def _is_rebound_after(
    displacement: np.ndarray,
    idx_start: int,
    *,
    lookahead_samples: int,
    negative_frac: float,
) -> bool:
    """Classify rebound by checking whether displacement is decreasing after idx_start."""
    displacement = np.asarray(displacement, dtype=float)

    lookahead = min(int(lookahead_samples), displacement.size - (idx_start + 1))
    if lookahead < 2:
        return False

    diffs = np.diff(displacement[idx_start : idx_start + lookahead + 1])
    if diffs.size == 0:
        return False

    negative = int(np.sum(diffs < 0))
    return negative >= max(2, int(float(negative_frac) * diffs.size))


def detect_impact_anchors(
    displacement: np.ndarray,
    force: np.ndarray,
    *,
    impulse: Optional[np.ndarray] = None,
    velocity: Optional[np.ndarray] = None,
    params: Optional[ImpactAnchorDetectionParams] = None,
) -> ImpactAnchors:
    """Detect relevant force–displacement anchor points for Impact tests.

    Implements the anchor-based extraction logic used by Phase 2 Impact analyses:
    - idx_f_peak: maximum force
    - idx_f_first0: first sample after idx_f_peak where force <= 0
    - idx_overtravel_max: max displacement between peak and first0 (densification/over-travel)
    - idx_sep: end-of-test marker
        - rebound -> min displacement after idx_f_first0
        - non-rebound -> max displacement (typically the end)
    - idx_delta_max: displacement index corresponding to maximum absorbed energy
        - rebound -> idx_overtravel_max if overtravel else idx_f_peak
        - non-rebound -> idx_sep
    """
    p = params or ImpactAnchorDetectionParams()

    displacement = np.asarray(displacement, dtype=float)
    force = np.asarray(force, dtype=float)

    n = int(min(displacement.size, force.size))
    if impulse is not None:
        n = int(min(n, np.asarray(impulse).size))
    if velocity is not None:
        n = int(min(n, np.asarray(velocity).size))
    if n <= 0:
        return ImpactAnchors(
            idx_contact_start=0,
            idx_f_peak=0,
            idx_f_first0=0,
            idx_overtravel_max=0,
            overtravel=False,
            idx_delta_max=0,
            idx_sep=0,
            idx_delta_min=None,
            idx_contact_end=0,
            force_stability_band=float('nan'),
            max_force=float('nan'),
        )

    displacement = displacement[:n]
    force = force[:n]
    if impulse is not None:
        impulse = np.asarray(impulse, dtype=float)[:n]
    if velocity is not None:
        velocity = np.asarray(velocity, dtype=float)[:n]

    max_force = float(np.nanmax(force))
    stability_band = float(p.force_stability_band) if p.force_stability_band is not None else float(p.force_stability_band_default)

    # Step 1: primary pulse anchors
    idx_f_peak = int(np.nanargmax(force))

    # Prefer instrument-channel onset when available; fallback to force-based.
    idx_contact_start: int = 0
    onset = None
    if velocity is not None:
        onset = _find_contact_start_index_from_velocity(
            velocity,
            idx_f_peak=idx_f_peak,
            window=int(p.force_moving_avg_window),
            sustain_samples=5,
            frac_of_peak=0.01,
            sigma_mult=1.5,
        )
    if onset is None and impulse is not None:
        onset = _find_contact_start_index_from_impulse(
            impulse,
            idx_f_peak=idx_f_peak,
            window=int(p.force_moving_avg_window),
            sustain_samples=5,
            frac_of_peak=0.01,
            sigma_mult=1.5,
        )
    if onset is None:
        onset = _find_contact_start_index(
            force,
            max_force=max_force,
            window=int(p.force_moving_avg_window),
            sustain_samples=5,
            frac_of_peak=0.02,
        )

    idx_contact_start = int(onset) if onset is not None else 0
    idx_f_first0 = _find_force_first_nonpositive_index(force, idx_f_peak)

    # Ensure onset is not after peak (if the heuristic triggers late due to noise).
    if int(idx_contact_start) > int(idx_f_peak):
        idx_contact_start = int(idx_f_peak)

    # Step 2: over-travel within [idx_f_peak, idx_f_first0]
    lo = min(idx_f_peak, idx_f_first0)
    hi = max(idx_f_peak, idx_f_first0)
    seg_disp = displacement[lo : hi + 1]
    idx_overtravel_max = lo + int(np.nanargmax(seg_disp)) if seg_disp.size else idx_f_peak
    overtravel = bool(displacement[idx_overtravel_max] > displacement[idx_f_peak])

    # Step 3: rebound vs non-rebound classification after idx_f_first0
    idx_delta_min: Optional[int] = None
    post_disp = displacement[idx_f_first0:]
    # Default end-of-test marker for non-rebound: max displacement after idx_f_first0
    idx_sep = int(idx_f_first0 + int(np.nanargmax(post_disp))) if post_disp.size else int(idx_f_first0)

    # Rebound rule (requested): rebound if there exists any displacement value
    # after idx_f_first0 that is lower than displacement[idx_f_first0].
    if post_disp.size:
        disp0 = float(displacement[int(idx_f_first0)])
        finite_post = post_disp[np.isfinite(post_disp)]
        is_rebound = bool(np.isfinite(disp0) and finite_post.size and (float(np.nanmin(finite_post)) < disp0))
        if is_rebound:
            idx_delta_min = int(idx_f_first0 + int(np.nanargmin(post_disp)))
            idx_sep = int(idx_delta_min)

    # Step 4: idx_delta_max used for energy segmentation.
    # - rebound: only absorption up to peak, plus possible post-peak densification
    #   within [idx_f_peak, idx_f_first0] (captured by idx_overtravel_max)
    # - non-rebound: absorption continues until the end-of-test (idx_sep)
    if idx_delta_min is not None:
        idx_delta_max = int(idx_overtravel_max) if overtravel else int(idx_f_peak)
    else:
        idx_delta_max = int(idx_sep)

    # Step 5: contact-end detection (idx_contact_end)
    # We intentionally keep idx_sep as an end-of-test marker. In rebound tests,
    # idx_sep corresponds to the post-impact displacement minimum (free-flight /
    # vibrations may be present). For energy metrics that must stop at the end of
    # contact, we detect a separate idx_contact_end.
    idx_contact_end = int(idx_sep)
    if idx_delta_min is not None:
        # Baseline-correct the post-contact force using the tail of the test
        # (assumed to be out of contact) and then find the first stable window
        # where |moving-average(force_corr)| <= band.
        tail_start = max(int(idx_f_first0), int(n - int(p.contact_baseline_tail_samples)))
        tail = force[tail_start:n]
        finite_tail = tail[np.isfinite(tail)]
        baseline = float(np.nanmedian(finite_tail)) if finite_tail.size else 0.0
        force_corr = force - baseline

        idx_contact_end = _find_force_first_stable_index(
            force_corr,
            int(idx_f_first0),
            window=int(p.force_moving_avg_window),
            band=float(stability_band),
            stable_samples=int(p.force_stable_samples),
        )
        # Ensure the detected contact end does not exceed the end-of-test marker.
        if int(idx_contact_end) > int(idx_sep):
            idx_contact_end = int(idx_sep)

    # Clamp indices
    def _clamp(i: int) -> int:
        return max(0, min(int(i), n - 1))

    idx_f_peak = _clamp(idx_f_peak)
    idx_contact_start = _clamp(idx_contact_start)
    idx_f_first0 = _clamp(idx_f_first0)
    idx_overtravel_max = _clamp(idx_overtravel_max)
    idx_delta_max = _clamp(idx_delta_max)
    idx_sep = _clamp(idx_sep)
    idx_contact_end = _clamp(idx_contact_end)
    if idx_delta_min is not None:
        idx_delta_min = _clamp(idx_delta_min)

    return ImpactAnchors(
        idx_contact_start=idx_contact_start,
        idx_f_peak=idx_f_peak,
        idx_f_first0=idx_f_first0,
        idx_overtravel_max=idx_overtravel_max,
        overtravel=overtravel,
        idx_delta_max=idx_delta_max,
        idx_sep=idx_sep,
        idx_delta_min=idx_delta_min,
        idx_contact_end=idx_contact_end,
        # Kept for compatibility; anchor logic now uses force<=0 rather than a stability band.
        force_stability_band=stability_band,
        max_force=max_force,
    )
