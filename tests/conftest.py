from __future__ import annotations

import os
import sys
from pathlib import Path


# Ensure repository root is importable even when pytest is invoked
# from a different working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


# Ensure matplotlib remains headless in CI/test environments.
os.environ.setdefault("MPLBACKEND", "Agg")
