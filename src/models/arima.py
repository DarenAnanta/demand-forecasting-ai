"""Automatic seasonal ARIMA per SKU (Hyndman & Khandakar, 2008) via statsforecast.

Calendar-aware variant (default): the model is fitted on the series of *open
days only* (closed days carry no information about demand and break the
weekly pattern), with a seasonal period equal to the number of open weekdays
(6 here: Mon-Fri + Sun). Forecasts are produced for the expected open days of
the horizon and placed back on the calendar; closed days get zero.
The ``arima_nocal`` ablation fits the raw calendar-day series with period 7.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.data.panel import PanelData
from src.models.base import Forecaster


def _auto_arima(Y: np.ndarray, season_length: int, horizon: int, n_jobs: int) -> np.ndarray:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, SeasonalNaive

    n, T = Y.shape
    ds = pd.date_range("2000-01-01", periods=T, freq="D")  # integer-like index; real dates not needed
    df = pd.DataFrame({"unique_id": np.repeat(np.arange(n), T), "ds": np.tile(ds.values, n),
                       "y": Y.reshape(-1).astype(float)})
    sf = StatsForecast(models=[AutoARIMA(season_length=season_length)], freq="D", n_jobs=n_jobs,
                       fallback_model=SeasonalNaive(season_length=season_length))
    fc = sf.forecast(df=df, h=horizon).sort_values(["unique_id", "ds"])
    return fc["AutoARIMA"].to_numpy().reshape(n, horizon)


class ArimaForecaster(Forecaster):
    """AutoARIMA with weekly seasonality, fitted independently for each SKU."""

    name = "arima"

    def __init__(self, season_length: int = 7, n_jobs: int = -1, calendar_aware: bool = True) -> None:
        super().__init__(calendar_aware=calendar_aware, season_length=season_length,
                         series="open_days (period = open weekdays)" if calendar_aware else "calendar_days")
        self.season_length = season_length
        self.n_jobs = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)

    def _predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        if not self.calendar_aware:
            return _auto_arima(hist.Y, self.season_length, horizon, self.n_jobs)
        cal = hist.operating_calendar()
        is_open_hist = np.asarray(hist.shop_total) > 0
        open_future = ~cal.is_closed(hist.future_dates(horizon))
        out = np.zeros((hist.n_skus, horizon), np.float32)
        n_open = int(open_future.sum())
        if n_open == 0:
            return out
        m = 7 - len(cal.closed_weekdays)  # open days per regular week
        out[:, open_future] = _auto_arima(hist.Y[:, is_open_hist], m, n_open, self.n_jobs)
        return out
