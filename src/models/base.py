"""Common forecaster interface.

Every model receives a ``PanelData`` truncated at the forecast origin and
returns a non-negative array of shape (n_skus, horizon). Local models
(naive, ARIMA, ...) compute forecasts from the history passed to ``predict``;
global models learn parameters in ``fit`` and can then forecast any SKU panel.

Operating calendar (D-021): with ``calendar_aware=True`` (default for every
model) forecasts on days the shop is expected to be closed are set to zero,
using the ``OperatingCalendar`` learned from the history at the origin. The
``*_nocal`` ablation variants switch this off.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np

from src.data.panel import PanelData


class Forecaster(ABC):
    """Abstract base class for all forecasting models."""

    name: str = "base"
    is_global: bool = False

    def __init__(self, calendar_aware: bool = True, **params) -> None:
        self.calendar_aware = calendar_aware
        self.params = params

    @property
    def run_params(self) -> dict:
        """Parameters recorded with each experiment run."""
        return {**self.params, "calendar_aware": self.calendar_aware}

    @staticmethod
    def closed_mask(hist: PanelData, horizon: int) -> np.ndarray:
        """Days (of the forecast horizon) on which the shop is expected to be closed."""
        return hist.operating_calendar().is_closed(hist.future_dates(horizon))

    def fit(self, hist: PanelData) -> "Forecaster":
        """Learn parameters from history (no-op for local models)."""
        return self

    @abstractmethod
    def _predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        ...

    def predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        """Forecast ``horizon`` days after the last day of ``hist`` (clipped at 0)."""
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        out = np.asarray(self._predict(hist, horizon), dtype=np.float32)
        if out.shape != (hist.n_skus, horizon):
            raise RuntimeError(f"{self.name}: expected shape {(hist.n_skus, horizon)}, got {out.shape}")
        out = np.clip(np.nan_to_num(out, nan=0.0), 0, None)
        if self.calendar_aware:
            out[:, self.closed_mask(hist, horizon)] = 0.0
        return out

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "Forecaster":
        return joblib.load(path)
