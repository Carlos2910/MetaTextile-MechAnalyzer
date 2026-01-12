from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from metatextile_mechanalyzer.analysis.impact.types import ImpactTestData
from metatextile_mechanalyzer.analysis.utils.impact_utils import (
    ImpactAnchorDetectionParams,
    ImpactTestId,
    detect_impact_anchors,
)


def _get_optional_column(df: pd.DataFrame, name: str) -> Optional[np.ndarray]:
    if name not in df.columns:
        return None
    try:
        return df[name].to_numpy(dtype=float)
    except Exception:
        return None


def build_impact_test_data(
    df: pd.DataFrame,
    *,
    file_path: Path,
    test_id: ImpactTestId,
    anchor_params: ImpactAnchorDetectionParams,
) -> ImpactTestData:
    """Extract canonical Impact channels, apply a shared finite mask, and compute anchors."""

    displacement = df['(mm)'].to_numpy(dtype=float)
    force = df['(N normalized)'].to_numpy(dtype=float)

    ecalc = _get_optional_column(df, 'Calculated energy (J)')
    vel = _get_optional_column(df, 'Calculated velocity (m/s)')
    impulse = _get_optional_column(df, 'Calculated impulse (Ns)')

    if displacement.size < 5 or force.size < 5:
        raise ValueError('Not enough data points for impact metrics')

    mask = np.isfinite(displacement) & np.isfinite(force)
    if ecalc is not None:
        mask &= np.isfinite(ecalc)
    if vel is not None:
        mask &= np.isfinite(vel)
    if impulse is not None:
        mask &= np.isfinite(impulse)

    displacement = displacement[mask]
    force = force[mask]
    if ecalc is not None:
        ecalc = ecalc[mask]
    if vel is not None:
        vel = vel[mask]
    if impulse is not None:
        impulse = impulse[mask]

    if displacement.size < 5:
        raise ValueError('Not enough finite points for impact metrics')

    anchors = detect_impact_anchors(
        displacement,
        force,
        impulse=impulse,
        velocity=vel,
        params=anchor_params,
    )

    return ImpactTestData(
        file_path=file_path,
        test_id=test_id,
        displacement_mm=displacement,
        force_n_normalized=force,
        energy_calc_j=ecalc,
        velocity_calc_m_s=vel,
        impulse_calc_ns=impulse,
        anchors=anchors,
    )
