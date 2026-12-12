"""Reproducibility helpers."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed python, numpy and (if installed) torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # torch is seeded only if already imported: importing it here would load its
    # bundled OpenMP runtime, which crashes LightGBM/XGBoost in the same process
    # (see ISSUES_AND_SOLUTIONS.md, ISSUE-005).
    import sys

    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)
