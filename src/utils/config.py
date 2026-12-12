"""Configuration loading and project-relative path resolution.

All paths in YAML configs are relative to the project root so that the
project never depends on absolute paths of a particular machine.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Return an absolute path; relative paths are resolved from the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=8)
def load_config(path: str | None = None) -> dict[str, Any]:
    """Load the main config (``configs/default.yaml`` or ``$DFAI_CONFIG``).

    If ``tuned_params_file`` is set and exists, its per-model parameters (written
    by ``scripts/tune.py`` from validation origins only) override the defaults
    in ``models``. The effective config is saved with every experiment run.
    """
    path = path or os.getenv("DFAI_CONFIG", "configs/default.yaml")
    cfg = _read_yaml(resolve_path(path))
    tuned_file = cfg.get("tuned_params_file")
    if tuned_file and resolve_path(tuned_file).exists() and not os.getenv("DFAI_IGNORE_TUNED"):
        tuned = _read_yaml(resolve_path(tuned_file)).get("models", {}) or {}
        for name, params in tuned.items():
            cfg.setdefault("models", {}).setdefault(name, {}).update(params or {})
        cfg["_tuned_models"] = sorted(tuned)
    return cfg


@lru_cache(maxsize=8)
def load_inventory_config(path: str | None = None) -> dict[str, Any]:
    """Load the inventory-simulation assumptions (``configs/inventory.yaml``)."""
    path = path or os.getenv("DFAI_INVENTORY_CONFIG", "configs/inventory.yaml")
    return _read_yaml(resolve_path(path))


def artifacts_dir() -> Path:
    """Directory holding trained models, forecasts and results.

    Overridable with ``$DFAI_ARTIFACTS_DIR`` (used by tests and Docker).
    """
    env = os.getenv("DFAI_ARTIFACTS_DIR")
    return resolve_path(env) if env else resolve_path(load_config()["paths"]["artifacts_dir"])
