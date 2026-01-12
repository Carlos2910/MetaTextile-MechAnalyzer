from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from metatextile_mechanalyzer.analysis.utils.impact_utils import ImpactAnchors, ImpactTestId


@dataclass(frozen=True)
class ImpactTestData:
    """Cleaned per-test data and derived anchors for Phase 2 impact analyses."""

    file_path: Path
    test_id: ImpactTestId

    displacement_mm: np.ndarray
    force_n_normalized: np.ndarray

    energy_calc_j: Optional[np.ndarray] = None
    velocity_calc_m_s: Optional[np.ndarray] = None
    impulse_calc_ns: Optional[np.ndarray] = None

    anchors: ImpactAnchors | None = None
