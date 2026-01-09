import importlib
import os
import sys


def test_run_analysis_argparse_smoke():
    """Smoke test: ensure run_analysis imports and argparse wiring works."""
    run_analysis = importlib.import_module("scripts.run_analysis")

    parser = run_analysis.create_parser()
    args = parser.parse_args(["--config", "configs/case-1", "--stiffness"])  # path need not exist

    assert args.config == "configs/case-1"
    assert args.stiffness is True


def test_run_plotting_argparse_smoke(monkeypatch):
    """Smoke test: ensure run_plotting imports and its argv preprocessing doesn't crash.

    This does NOT execute plotting or require any data. It only exercises the flag handling
    in pipeline/run_plotting.py and ensures imports are valid.
    """
    # Ensure headless-friendly backend before importing matplotlib-heavy modules.
    os.environ.setdefault("MPLBACKEND", "Agg")

    run_plotting = importlib.import_module("scripts.run_plotting")

    # Avoid importing matplotlib/seaborn or touching filesystem/data.
    monkeypatch.setattr(run_plotting, "_get_plot_main", lambda: (lambda: None))

    # Include run_plotting custom flags + base flags, but also include --save-default-config
    # so the auto-generation block is skipped after plot_main.
    argv = [
        "run_plotting.py",
        "--config",
        "case-1",
        "--roi-mode",
        "per_type",
        "--e-init-method",
        "endpoints",
        "--no-auto-generate",
        "--skip-roi",
        "--save-default-config",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    # Should not raise.
    run_plotting.main()


def test_heavy_module_imports_smoke():
    """Smoke test: import heavier modules without executing analysis.

    Goal: catch missing runtime deps (e.g., scipy/plotly) or lingering legacy import paths.
    """
    os.environ.setdefault("MPLBACKEND", "Agg")

    modules = [
        # Core interactive utilities
        "metatextile_mechanalyzer.core.interactive_roi_selector",
        "metatextile_mechanalyzer.core.auto_config_generator",
        # Analysis entrypoints/utilities
        "metatextile_mechanalyzer.analysis.utils.curve_analysis",
        "metatextile_mechanalyzer.analysis.utils.plot_utils",
        "metatextile_mechanalyzer.analysis.utils.output_utils",
        # Stiffness analyses
        "metatextile_mechanalyzer.analysis.stiffness.initial_modulus",
        "metatextile_mechanalyzer.analysis.stiffness.load_bearing",
        "metatextile_mechanalyzer.analysis.stiffness.modulus_variation_analysis",
        "metatextile_mechanalyzer.analysis.stiffness.ashby_analysis",
        # Energy / recovery
        "metatextile_mechanalyzer.analysis.energy_and_recovery.absorption_analysis",
        "metatextile_mechanalyzer.analysis.energy_and_recovery.multicycle_analysis",
        # Friction
        "metatextile_mechanalyzer.analysis.friction.friction_analysis",
    ]

    for name in modules:
        mod = importlib.import_module(name)
        assert mod is not None
