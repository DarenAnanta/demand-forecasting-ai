"""Rolling-origin (walk-forward) backtesting engine.

At each origin the panel is truncated with ``PanelData.truncate`` before any
model sees it, so neither fitting nor feature construction can access the
evaluation window.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.data.panel import PanelData
from src.evaluation import metrics as M
from src.evaluation.report import point_metrics
from src.models.base import Forecaster
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    runs: list[dict] = field(default_factory=list)
    scales: pd.DataFrame = field(default_factory=pd.DataFrame)
    extras: dict = field(default_factory=dict)


def train_revenue(hist: PanelData, days: int = 28) -> np.ndarray:
    """Revenue of each SKU over the last ``days`` days of the history."""
    return np.nansum(hist.Y[:, -days:] * np.nan_to_num(hist.P[:, -days:]), axis=1)


def run_backtest(
    panel: PanelData,
    model_factory: Callable[[str], Forecaster],
    model_names: list[str],
    origins: list[int],
    horizon: int,
    level_groups: dict[str, np.ndarray],
    on_run: Callable[[dict, Forecaster], None] | None = None,
    save_dir: Path | None = None,
) -> BacktestResult:
    """Fit/predict every model at every origin and collect long-format predictions."""
    preds, runs, scales, extras = [], [], [], {}
    for o in origins:
        if o + horizon >= panel.n_days:
            raise ValueError(f"origin {o} + horizon exceeds data")
        hist = panel.truncate(o)
        actual = panel.Y[:, o + 1: o + 1 + horizon]
        dates = panel.dates[o + 1: o + 1 + horizon]
        scale = M.rmsse_scale(hist.Y)
        rev = train_revenue(hist)
        scales.append(pd.DataFrame({"origin": o, "sku": panel.sku_ids, "scale": scale, "revenue_28": rev}))
        for name in model_names:
            model = model_factory(name)
            t0 = time.perf_counter()
            model.fit(hist)
            t_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            yhat = model.predict(hist, horizon)
            t_pred = time.perf_counter() - t0

            r = M.rmsse(actual, yhat, scale)
            w, per_level = M.wrmsse(actual, yhat, hist.Y, rev, level_groups)
            met = point_metrics(actual, yhat) | {"RMSSE": float(np.nanmean(r)), "WRMSSE": w}
            met |= {f"WRMSSE_{k}": v for k, v in per_level.items()}
            run = {"model": name, "origin": int(o), "origin_date": str(panel.dates[o].date()), "horizon": horizon,
                   "n_skus": panel.n_skus, "train_time_s": t_fit, "infer_time_s": t_pred,
                   "params": dict(model.run_params), "metrics": met}
            runs.append(run)
            log.info("origin=%s model=%-15s WRMSSE=%.4f RMSSE=%.4f MAE=%.3f fit=%.1fs pred=%.1fs",
                     run["origin_date"], name, w, met["RMSSE"], met["MAE"], t_fit, t_pred)
            preds.append(pd.DataFrame({
                "model": name, "origin": o, "sku": np.repeat(panel.sku_ids, horizon),
                "h": np.tile(np.arange(1, horizon + 1), panel.n_skus), "date": np.tile(dates.values, panel.n_skus),
                "y": actual.reshape(-1), "yhat": yhat.reshape(-1),
            }))
            if hasattr(model, "feature_importance"):
                extras.setdefault("feature_importance", {})[f"{name}@{o}"] = model.feature_importance()
            if getattr(model, "history", None):
                extras.setdefault("training_history", {})[f"{name}@{o}"] = model.history
            if on_run:
                on_run(run, model)
            if save_dir is not None and o == origins[-1]:
                save_dir.mkdir(parents=True, exist_ok=True)
                model.save(save_dir / f"{name}.joblib")
    pred_df = pd.concat(preds, ignore_index=True)
    pred_df["model"] = pred_df["model"].astype("category")
    pred_df["sku"] = pred_df["sku"].astype("category")
    return BacktestResult(pred_df, runs, pd.concat(scales, ignore_index=True), extras)
