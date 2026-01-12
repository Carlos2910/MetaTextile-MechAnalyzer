import csv
from pathlib import Path

from metatextile_mechanalyzer.plotting.plot_tests import _read_and_clean_impact_csv
from metatextile_mechanalyzer.core.sample_name_parser import parse_sample_name


def _write_rows(path: Path, rows: list[list[object]]):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def test_parse_sample_name_ignores_impact_energy_token():
    parsed = parse_sample_name("AW6-4x4_100-8J-#1")
    assert parsed is not None
    assert parsed.arch_prefix == "AW"
    assert parsed.num_fibers == 6
    assert parsed.repetitions_x == 4
    assert parsed.repetitions_y == 4
    assert parsed.gap_values == [100.0]
    assert parsed.sample_number == 1


def test_read_and_clean_impact_csv_drops_precontact_and_normalizes(tmp_path: Path):
    # Minimal Impact-style CSV: header row + units row + data rows
    rows = [
        [
            "Point ID",
            "Time",
            "Force",
            "Calculated velocity",
            "Calculated energy",
            "Calculated displacement",
            "Calculated impulse",
        ],
        ["Rows", "ms", "N", "m/s", "J", "mm", "Ns"],
        # Some real exports include a trailing comma -> an extra empty field.
        [1, -1.0, 10.0, "", "", "", "", ""],
        [2, -0.5, 11.0, "", "", "", "", ""],
        [3, 0.0, 20.0, 1.0, 2.0, 0.5, 0.1, ""],
        [4, 0.1, 22.0, 1.2, 2.2, 0.7, 0.2, ""],
    ]

    path = tmp_path / "impact_raw.csv"
    _write_rows(path, rows)

    df, cleaned = _read_and_clean_impact_csv(path)
    assert cleaned is True

    # Column names should include the normalized labels used elsewhere in the repo
    assert "Force (N normalized)" in df.columns
    assert "Calculated displacement (mm)" in df.columns

    # Canonical aliases used throughout Phase 2 code
    assert "(N normalized)" in df.columns
    assert "(mm)" in df.columns

    # Pre-contact rows should be removed: only the contact rows remain
    assert len(df) == 2

    # First row should be normalized to all zeros
    numeric_cols = [
        "Time (ms)",
        "Force (N normalized)",
        "Calculated velocity (m/s)",
        "Calculated energy (J)",
        "Calculated displacement (mm)",
        "Calculated impulse (Ns)",
    ]
    for col in numeric_cols:
        assert abs(float(df.loc[0, col])) < 1e-12

    # Second row should be shifted by the baseline (row 0 before normalization)
    assert abs(float(df.loc[1, "Force (N normalized)"]) - 2.0) < 1e-12
    assert abs(float(df.loc[1, "Calculated displacement (mm)"]) - 0.2) < 1e-12


def test_read_and_clean_impact_csv_truncates_tail_by_displacement_multiplier(tmp_path: Path):
    # Crafted signal:
    # - Force peaks at index 2 (after baseline row)
    # - First post-peak local minimum occurs at index 4
    # - After that, displacement eventually exceeds 2 * d_max -> should truncate
    rows = [
        [
            "Point ID",
            "Time",
            "Force",
            "Calculated velocity",
            "Calculated energy",
            "Calculated displacement",
            "Calculated impulse",
        ],
        ["Rows", "ms", "N", "m/s", "J", "mm", "Ns"],
        # Baseline/contact start row (already all columns present)
        [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ""],
        [1, 0.1, 1.0, 0.0, 0.0, 0.5, 0.0, ""],
        [2, 0.2, 5.0, 0.0, 0.0, 1.0, 0.0, ""],  # max force, d_max=1.0
        [3, 0.3, 2.0, 0.0, 0.0, 1.2, 0.0, ""],
        [4, 0.4, 1.0, 0.0, 0.0, 1.1, 0.0, ""],  # first local min after peak
        [5, 0.5, 3.0, 0.0, 0.0, 1.3, 0.0, ""],
        [6, 0.6, 2.0, 0.0, 0.0, 2.1, 0.0, ""],  # exceeds 2*d_max => truncate BEFORE this
        [7, 0.7, 1.5, 0.0, 0.0, 2.2, 0.0, ""],
    ]

    path = tmp_path / "impact_tail.csv"
    _write_rows(path, rows)

    df, mutated = _read_and_clean_impact_csv(path)
    assert mutated is True

    disp_col = "Calculated displacement (mm)"
    assert disp_col in df.columns

    # Ensure truncation happened: max displacement should be <= 2.0
    assert float(df[disp_col].max()) <= 2.0
    # And the row that would have exceeded 2.0 is gone
    assert not (df[disp_col] > 2.0).any()
