"""Run provenance: git commit, library versions, data fingerprint (model versioning)."""
from __future__ import annotations

import importlib.metadata as md
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import PROJECT_ROOT, load_config, resolve_path

LIBRARIES = ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "statsforecast", "torch", "scipy",
             "fastapi", "streamlit", "mlflow", "sqlalchemy"]


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (out.stdout.strip() + ("-dirty" if dirty else "")) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def library_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for lib in LIBRARIES:
        try:
            out[lib] = md.version(lib)
        except md.PackageNotFoundError:
            out[lib] = "not installed"
    return out


def data_fingerprint() -> dict[str, Any]:
    rep = resolve_path(load_config()["paths"]["processed_dir"]) / "data_report.json"
    if not rep.exists():
        return {}
    d = json.loads(rep.read_text())
    return {k: d.get(k) for k in ("panel_sha256", "n_skus_selected", "start", "end", "selection_cutoff")}


def provenance(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "platform": f"{platform.system()} {platform.machine()}", "libraries": library_versions(),
            "data": data_fingerprint(), **(extra or {})}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
