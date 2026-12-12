"""Out-of-process inference for PyTorch models (see ISSUE-005: OpenMP conflict).

Protocol: JSON on stdin ``{"path": "<model .joblib>", "skus": [...], "origin": int | null,
"horizon": int}`` (the path must lie inside ``artifacts/models``) -> JSON on stdout ``{"skus": [...], "forecast": [[...], ...]}``.
``origin = null`` forecasts after the last observed day.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

from src.forecasting.data_access import load_panel
from src.utils.config import artifacts_dir


def main() -> None:
    req = json.loads(sys.stdin.read())
    root = (artifacts_dir() / "models").resolve()
    path = Path(req["path"]).resolve()
    if root not in path.parents or path.suffix != ".joblib":
        raise SystemExit(f"refusing to load a model outside {root}")
    model = joblib.load(path)
    panel = load_panel()
    if req.get("skus"):
        panel = panel.select(req["skus"])
    hist = panel if req.get("origin") is None else panel.truncate(int(req["origin"]))
    fc = model.predict(hist, int(req["horizon"]))
    json.dump({"skus": hist.sku_ids.tolist(), "forecast": fc.round(4).tolist()}, sys.stdout)


if __name__ == "__main__":
    main()
