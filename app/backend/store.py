"""Read-only access to processed data, experiment outputs and saved models."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.backend.settings import settings
from src.data.panel import PanelData
from src.forecasting.data_access import load_panel
from src.models.base import Forecaster
from src.models.registry import MAIN_MODELS, TORCH_MODELS, build_model
from src.utils.config import PROJECT_ROOT, artifacts_dir, load_config, resolve_path
from src.utils.logging import get_logger

log = get_logger("api.store")
LOCAL_MODELS = {"naive", "seasonal_naive", "moving_average", "arima"}


class ArtifactStore:
    """Lazily loaded artifacts shared by all requests."""

    def __init__(self) -> None:
        self.cfg = load_config()
        self.results_dir = resolve_path(os.getenv("DFAI_RESULTS_DIR", "experiments/results"))

    # ---- run / data ---------------------------------------------------------
    @cached_property
    def run_tag(self) -> str | None:
        if settings.run_tag:
            return settings.run_tag
        f = artifacts_dir() / "LATEST_RUN"
        return f.read_text().strip() if f.exists() else None

    @property
    def run_dir(self) -> Path:
        return artifacts_dir() / "results" / (self.run_tag or "")

    @cached_property
    def panel(self) -> PanelData:
        return load_panel()

    @cached_property
    def sku_index(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.panel.sku_ids)}

    @cached_property
    def run_config(self) -> dict[str, Any]:
        f = self.run_dir / "config.json"
        return json.loads(f.read_text()) if self.run_tag and f.exists() else {}

    @cached_property
    def test_origin(self) -> int:
        """Origin of the backtest mode: the last test origin of the run (its window is fully observed)."""
        split = self.run_config.get("split", {})
        if split.get("test"):
            return int(split["test"][-1])
        return self.panel.n_days - 1 - self.cfg["experiment"]["horizon"]

    @cached_property
    def calendar(self) -> dict[str, Any]:
        return self.panel.operating_calendar().describe()

    @cached_property
    def data_report(self) -> dict[str, Any]:
        f = resolve_path(self.cfg["paths"]["processed_dir"]) / "data_report.json"
        return json.loads(f.read_text()) if f.exists() else {}

    @cached_property
    def daily_totals(self) -> pd.DataFrame:
        f = resolve_path(self.cfg["paths"]["processed_dir"]) / "panel_all.parquet"
        if f.exists():
            df = pd.read_parquet(f, columns=["Date", "sales", "revenue"])
            return df.groupby("Date")[["sales", "revenue"]].sum().reset_index()
        Y, P = self.panel.Y, np.nan_to_num(self.panel.P)
        return pd.DataFrame({"Date": self.panel.dates, "sales": Y.sum(0), "revenue": (Y * P).sum(0)})

    def check_sku(self, sku: str) -> int:
        if sku not in self.sku_index:
            raise KeyError(sku)
        return self.sku_index[sku]

    # ---- experiment outputs -------------------------------------------------
    def read_csv(self, name: str) -> pd.DataFrame:
        f = self.results_dir / name
        return pd.read_csv(f) if f.exists() else pd.DataFrame()

    def read_json(self, name: str) -> dict[str, Any]:
        f = self.results_dir / name
        return json.loads(f.read_text()) if f.exists() else {}

    @cached_property
    def predictions(self) -> pd.DataFrame:
        files = sorted(self.run_dir.glob("predictions_*.parquet")) if self.run_tag else []
        if not files:
            return pd.DataFrame(columns=["model", "origin", "sku", "h", "date", "y", "yhat"])
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        df["model"] = df["model"].astype(str); df["sku"] = df["sku"].astype(str)
        return df

    @lru_cache(maxsize=32)  # noqa: B019 - store is a process-wide singleton
    def error_windows(self, model: str, origin: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """(actual, forecast) matrices (n_skus, H) of ``model`` for every stored backtest
        window that is fully observed at ``origin`` (window end <= origin): the
        out-of-sample error history used for the safety stock. No look-ahead."""
        H = self.cfg["experiment"]["horizon"]
        p = self.predictions[self.predictions.model == model]
        out = []
        for o in sorted(int(x) for x in p.origin.unique()):
            if o + H > origin:
                continue
            g = p[p.origin == o]
            F = np.full((self.panel.n_skus, H), np.nan)
            F[g.sku.map(self.sku_index).to_numpy(), g.h.to_numpy() - 1] = g.yhat.to_numpy()
            out.append((self.panel.Y[:, o + 1: o + 1 + H].astype(float), F))
        return out

    def past_windows(self, model: str, sku_idx: int, origin: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(A[sku_idx], F[sku_idx]) for A, F in self.error_windows(model, origin)]

    # ---- models -------------------------------------------------------------
    @property
    def model_dir(self) -> Path:
        return artifacts_dir() / "models" / (self.run_tag or "")

    def model_path(self, name: str, mode: str) -> Path:
        """backtest -> model fitted at the last test origin; future -> refit on the full history."""
        return self.model_dir / ("backtest" if mode == "backtest" else "production") / f"{name}.joblib"

    @cached_property
    def manifest(self) -> dict[str, Any]:
        f = self.model_dir / "manifest.json"
        return json.loads(f.read_text()) if self.run_tag and f.exists() else {}

    def available_models(self, mode: str = "backtest") -> list[str]:
        """Models that can produce a forecast in ``mode``: statistical models are refitted per
        request (they have no stored state); ML/DL models need a saved artifact."""
        return [m for m in MAIN_MODELS if m in LOCAL_MODELS or self.model_path(m, mode).exists()]

    @lru_cache(maxsize=16)  # noqa: B019 - store is a process-wide singleton
    def model(self, name: str, mode: str) -> Forecaster:
        if name in TORCH_MODELS:
            raise RuntimeError("torch models are served out-of-process")
        if name in LOCAL_MODELS:
            return build_model(name, self.cfg)
        path = self.model_path(name, mode)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact missing: {path.relative_to(PROJECT_ROOT)}. "
                                    "Run scripts/run_experiments.py --save-models --refit-full")
        return Forecaster.load(path)

    def forecast(self, model: str, skus: list[str], mode: str, horizon: int) -> np.ndarray:
        """Forecast ``horizon`` days for ``skus`` from the backtest origin or after the last day."""
        origin = self.test_origin if mode == "backtest" else None
        if model in TORCH_MODELS:
            path = self.model_path(model, mode)
            if not path.exists():
                raise FileNotFoundError(f"Model artifact missing for {model} ({mode})")
            req = json.dumps({"path": str(path), "skus": skus, "origin": origin, "horizon": horizon})
            proc = subprocess.run([sys.executable, "-m", "src.models.torch_worker"], input=req, capture_output=True,
                                  text=True, cwd=PROJECT_ROOT, timeout=settings.torch_worker_timeout_s)
            if proc.returncode != 0:
                raise RuntimeError(f"torch worker failed: {proc.stderr[-500:]}")
            return np.asarray(json.loads(proc.stdout)["forecast"], float)
        panel = self.panel.select(skus)
        hist = panel.truncate(origin) if origin is not None else panel
        return self.model(model, mode).predict(hist, horizon)


@lru_cache(maxsize=1)
def get_store() -> ArtifactStore:
    return ArtifactStore()
