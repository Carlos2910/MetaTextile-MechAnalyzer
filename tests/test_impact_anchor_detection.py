import numpy as np

from metatextile_mechanalyzer.analysis.utils.impact_utils import (
    ImpactAnchorDetectionParams,
    detect_impact_anchors,
)


def test_detect_impact_anchors_rebound_case():
    n = 300
    idx_peak = 50
    idx_first0 = 170

    # Force: peak at idx_peak, then settle to 0 for a long tail
    force = np.zeros(n, dtype=float)
    force[idx_peak] = 100.0
    force[idx_peak + 1 : idx_first0] = 40.0
    force[idx_first0:] = 0.0

    # Displacement: increasing through the primary pulse, then rebounds (decreases)
    displacement = np.zeros(n, dtype=float)
    displacement[:160] = np.linspace(0, 20, 160)
    # Make it decrease down to a minimum, then increase again
    displacement[160:260] = np.linspace(20, 5, 100)
    displacement[260:] = np.linspace(5, 8, n - 260)

    params = ImpactAnchorDetectionParams(force_stability_band=25.0)
    anchors = detect_impact_anchors(displacement, force, params=params)

    assert anchors.idx_f_peak == idx_peak
    assert anchors.idx_f_first0 >= anchors.idx_f_peak

    # First non-positive force sample after peak
    assert anchors.idx_f_first0 == idx_first0

    # Rebound: should pick the global minimum displacement after idx_f_first0
    assert anchors.idx_delta_min is not None
    assert anchors.idx_sep == anchors.idx_delta_min
    post = displacement[anchors.idx_f_first0 :]
    assert displacement[anchors.idx_delta_min] == np.min(post)


def test_detect_impact_anchors_saturated_case():
    n = 250
    idx_peak = 40
    idx_first0 = 70

    force = np.zeros(n, dtype=float)
    force[idx_peak] = 120.0
    force[idx_peak + 1 : idx_first0] = 60.0
    force[idx_first0:] = 0.0

    # Displacement keeps increasing (no rebound) after idx_f_first0
    displacement = np.linspace(0, 30, n)

    params = ImpactAnchorDetectionParams(force_stability_band=25.0)
    anchors = detect_impact_anchors(displacement, force, params=params)

    assert anchors.idx_f_peak == idx_peak
    assert anchors.idx_f_first0 == idx_first0

    # Saturated: separation is the maximum displacement index after idx_f_first0, no delta_min
    assert anchors.idx_delta_min is None
    assert anchors.idx_sep == anchors.idx_delta_max
    assert anchors.idx_sep == (n - 1)
