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

from src.data.panel import PanelData
from src.forecasting.data_access import load_panel
from src.models.base import Forecaster
from src.models.registry import MODEL_INFO, TORCH_MODELS, build_model
from src.utils.config import PROJECT_ROOT, artifacts_dir, load_config, resolve_path
from src.utils.logging import get_logger

from app.backend.settings import settings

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
    def test_origin(self) -> int:
        e = self.cfg["experiment"]
        return self.panel.n_days - 1 - e["horizon"]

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

    @cached_property
    def sigma(self) -> pd.DataFrame:
        f = self.run_dir / "sigma.parquet"
        return pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["model", "sku", "sigma", "for_origin"])

    def sigma_for(self, model: str, sku: str, mode: str) -> float | None:
        key = self.test_origin if mode == "backtest" else -1
        s = self.sigma
        v = s[(s.model == model) & (s.sku == sku) & (s.for_origin == key)]["sigma"]
        return float(v.iloc[0]) if len(v) else None

    # ---- models -------------------------------------------------------------
    def available_models(self) -> list[str]:
        mdir = artifacts_dir() / "models"
        return [m for m in MODEL_INFO if m in LOCAL_MODELS or (mdir / f"{m}.joblib").exists()]

    @lru_cache(maxsize=16)  # noqa: B019 - store is a process-wide singleton
    def model(self, name: str) -> Forecaster:
        if name in TORCH_MODELS:
            raise RuntimeError("torch models are served out-of-process")
        if name in LOCAL_MODELS:
            return build_model(name, self.cfg)
        path = artifacts_dir() / "models" / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model artifact missing: {path}. Run scripts/run_experiments.py --save-models")
        return Forecaster.load(path)

    def forecast(self, model: str, skus: list[str], mode: str, horizon: int) -> np.ndarray:
        """Forecast ``horizon`` days for ``skus`` from the test origin or the last day."""
        origin = self.test_origin if mode == "backtest" else None
        if model in TORCH_MODELS:
            if model not in self.available_models():
                raise FileNotFoundError(f"Model artifact missing for {model}")
            req = json.dumps({"model": model, "skus": skus, "origin": origin, "horizon": horizon})
            proc = subprocess.run([sys.executable, "-m", "src.models.torch_worker"], input=req, capture_output=True,
                                  text=True, cwd=PROJECT_ROOT, timeout=settings.torch_worker_timeout_s)
            if proc.returncode != 0:
                raise RuntimeError(f"torch worker failed: {proc.stderr[-500:]}")
            return np.asarray(json.loads(proc.stdout)["forecast"], float)
        panel = self.panel.select(skus)
        hist = panel.truncate(origin) if origin is not None else panel
        return self.model(model).predict(hist, horizon)


@lru_cache(maxsize=1)
def get_store() -> ArtifactStore:
    return ArtifactStore()
