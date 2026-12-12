"""Benchmark methods (Hyndman & Athanasopoulos, FPP3, ch. 5).

With ``calendar_aware=True`` (default) the estimates use *open days only*
(days with shop-level sales in the history) and the base class sets forecasts
for expected closed days to zero. Without it (``*_nocal`` ablation variants)
the textbook versions on the raw calendar-day series are used.
"""
from __future__ import annotations

import numpy as np

from src.data.panel import PanelData
from src.models.base import Forecaster


def _open_history(hist: PanelData) -> np.ndarray:
    """Boolean mask of observed open days in the history (shop-level sales > 0)."""
    return np.asarray(hist.shop_total) > 0


class NaiveForecaster(Forecaster):
    """Repeat the last observed value (calendar-aware: of the last open day)."""

    name = "naive"

    def _predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        if self.calendar_aware:
            open_idx = np.flatnonzero(_open_history(hist))
            last = hist.Y[:, open_idx[-1]: open_idx[-1] + 1] if len(open_idx) else np.zeros((hist.n_skus, 1))
        else:
            last = hist.Y[:, -1:]
        return np.repeat(last, horizon, axis=1)


class SeasonalNaiveForecaster(Forecaster):
    """Value of the same weekday one season earlier.

    Calendar-aware: if that day was closed (e.g. a bank holiday), go back
    further in steps of ``season_length`` until an open day is found.
    """

    name = "seasonal_naive"

    def __init__(self, season_length: int = 7, calendar_aware: bool = True) -> None:
        super().__init__(calendar_aware=calendar_aware, season_length=season_length)
        self.m = season_length

    def _predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        T = hist.n_days
        if not self.calendar_aware:
            last = hist.Y[:, -self.m:]
            reps = int(np.ceil(horizon / self.m))
            return np.tile(last, reps)[:, :horizon]
        is_open = _open_history(hist)
        out = np.zeros((hist.n_skus, horizon), np.float32)
        for h in range(1, horizon + 1):
            j = T - 1 + h - self.m * int(np.ceil(h / self.m))  # most recent same-weekday day <= T-1
            while j >= 0 and not is_open[j]:
                j -= self.m
            if j >= 0:
                out[:, h - 1] = hist.Y[:, j]
        return out


class MovingAverageForecaster(Forecaster):
    """Flat forecast equal to the mean demand of the last ``window`` days.

    Calendar-aware: the mean is taken over the open days inside the window,
    so closed days neither dilute the level nor receive demand.
    """

    name = "moving_average"

    def __init__(self, window: int = 28, calendar_aware: bool = True) -> None:
        super().__init__(calendar_aware=calendar_aware, window=window)
        self.window = window

    def _predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        Yw = hist.Y[:, -self.window:]
        if self.calendar_aware:
            is_open = _open_history(hist)[-self.window:]
            mean = Yw[:, is_open].mean(axis=1, keepdims=True) if is_open.any() else np.zeros((hist.n_skus, 1))
        else:
            mean = Yw.mean(axis=1, keepdims=True)
        return np.repeat(mean, horizon, axis=1)
