"""Leakage-safe, origin-based features for global multi-horizon models.

For a forecast origin ``o`` (last observed day) and horizon ``h`` the target is
``y[o + h]``. Every demand/price feature is computed from ``y[: o + 1]`` only;
calendar features describe the *target* date and are known in advance. This is
the "direct" strategy with the horizon as an input feature, so one model serves
all horizons 1..H without recursive error accumulation.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.data.calendar import OperatingCalendar, calendar_features
from src.data.panel import PanelData

N_LAGS = 14
WINDOWS = (7, 14, 28, 56, 112)
N_SAME_WEEKDAY = 4


def _nanmean(a: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=1)


def origin_features(Y: np.ndarray, P: np.ndarray, o: int) -> dict[str, np.ndarray]:
    """Per-SKU features observable at origin ``o`` (uses columns ``<= o`` only)."""
    hist = Y[:, : o + 1]
    n = hist.shape[0]
    f: dict[str, np.ndarray] = {}
    for k in range(1, N_LAGS + 1):
        j = o - k + 1
        f[f"lag_{k}"] = hist[:, j] if j >= 0 else np.full(n, np.nan, np.float32)
    for w in WINDOWS:
        f[f"mean_{w}"] = hist[:, max(0, o - w + 1):].mean(axis=1)
    last28 = hist[:, max(0, o - 27):]
    f["std_28"] = last28.std(axis=1)
    f["max_28"] = last28.max(axis=1)
    f["zero_share_28"] = (last28 == 0).mean(axis=1)
    last56 = hist[:, max(0, o - 55):]
    f["nonzero_mean_56"] = _nanmean(np.where(last56 > 0, last56, np.nan))
    f["trend_28_112"] = f["mean_28"] / (f["mean_112"] + 1e-3)

    pos = hist > 0
    any_sale = pos.any(axis=1)
    last_idx = np.where(any_sale, o - np.argmax(pos[:, ::-1], axis=1), -1)
    first_idx = np.where(any_sale, np.argmax(pos, axis=1), o)
    f["days_since_sale"] = np.where(any_sale, o - last_idx, o + 1).astype(np.float32)
    f["age"] = (o - first_idx).astype(np.float32)

    ph = P[:, : o + 1]
    f["price_28"] = _nanmean(ph[:, max(0, o - 27):])
    f["price_ratio_112"] = f["price_28"] / (_nanmean(ph[:, max(0, o - 111):]) + 1e-6)
    return {k: np.asarray(v, np.float32) for k, v in f.items()}


def same_weekday_features(Y: np.ndarray, o: int, h: int) -> dict[str, np.ndarray]:
    """Demand on the most recent observed days sharing the target's weekday."""
    t = o + h
    base = t - 7 * int(np.ceil(h / 7))  # most recent same-weekday day <= o
    vals = []
    for k in range(N_SAME_WEEKDAY):
        j = base - 7 * k
        vals.append(Y[:, j] if j >= 0 else np.full(Y.shape[0], np.nan, np.float32))
    out = {f"sw_{k + 1}": v for k, v in enumerate(vals)}
    out["sw_mean"] = _nanmean(np.stack(vals, axis=1))
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def _rows_for_origin(panel: PanelData, o: int, horizons: range, target_dates: pd.DatetimeIndex, with_target: bool,
                     calendar: OperatingCalendar) -> pd.DataFrame:
    of = origin_features(panel.Y, panel.P, o)
    cal = calendar_features(target_dates, calendar.is_closed(target_dates))
    frames = []
    for i, h in enumerate(horizons):
        d = {**of, **same_weekday_features(panel.Y, o, h)}
        for c in cal.columns:
            d[c] = np.full(panel.n_skus, cal[c].iloc[i])
        d["h"] = np.full(panel.n_skus, h, np.int16)
        d["sku_idx"] = np.arange(panel.n_skus, dtype=np.int32)
        d["origin"] = np.full(panel.n_skus, o, np.int32)
        if with_target:
            d["target"] = panel.Y[:, o + h]
        frames.append(pd.DataFrame(d))
    return pd.concat(frames, ignore_index=True)


FEATURE_EXCLUDE = {"sku_idx", "origin", "target"}

# Feature groups used by the ablation study (``drop_features`` of tree models).
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "lags": tuple(f"lag_{k}" for k in range(1, N_LAGS + 1)),
    "same_weekday": tuple(f"sw_{k}" for k in range(1, N_SAME_WEEKDAY + 1)) + ("sw_mean",),
    "price": ("price_28", "price_ratio_112"),
    "calendar": ("dow", "dom", "month", "weekofyear", "is_holiday", "is_closed", "days_to_xmas"),
    "seasonal_calendar": ("dom", "month", "weekofyear", "days_to_xmas"),
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model input columns (everything except identifiers and target)."""
    return [c for c in df.columns if c not in FEATURE_EXCLUDE]


def build_training_set(panel: PanelData, horizon: int, step: int, min_history: int) -> pd.DataFrame:
    """Stack (origin, horizon) examples whose targets lie inside ``panel``.

    Origins are placed every ``step`` days going back from the second-to-last
    day so the most recent dynamics are represented; horizons that would run
    past the end of the panel are dropped (never padded).
    """
    T = panel.n_days
    cal = panel.operating_calendar()  # rules known at the forecast origin (end of ``panel``)
    frames = []
    for o in range(T - 2, min_history - 2, -step):
        hs = range(1, min(horizon, T - 1 - o) + 1)
        tdates = panel.dates[o + 1: o + 1 + len(hs)]
        frames.append(_rows_for_origin(panel, o, hs, tdates, with_target=True, calendar=cal))
    if not frames:
        raise ValueError("Panel too short for the requested min_history")
    return pd.concat(frames, ignore_index=True)


def build_prediction_set(panel: PanelData, horizon: int) -> pd.DataFrame:
    """Feature rows for forecasting ``horizon`` days after the panel's last day."""
    o = panel.n_days - 1
    return _rows_for_origin(panel, o, range(1, horizon + 1), panel.future_dates(horizon), with_target=False,
                            calendar=panel.operating_calendar())
