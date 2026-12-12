"""Forecast accuracy metrics.

Definitions (y = actual, ŷ = forecast, e = y − ŷ, n = number of points):

* MAE   = mean(|e|)
* RMSE  = sqrt(mean(e²))
* MAPE  = 100 · mean(|e| / y) over points with y > 0 only (undefined for y = 0);
          the share of points used is reported separately as coverage.
* sMAPE = 100 · mean(2|e| / (|y| + |ŷ|)), with 0/0 := 0.
* WAPE  = Σ|e| / Σ|y|  (a.k.a. MAD/mean ratio; robust to zeros at aggregate level)
* RMSSE (Makridakis et al., 2022) for series i with training history x:
          sqrt( mean_h(e²) / mean_t((x_t − x_{t−1})²) ), the denominator computed
          from the first non-zero observation onwards (as in M5).
* WRMSSE = Σ_levels (1/L) Σ_series w_s · RMSSE_s, with w_s the revenue share of
          the series within its level over the last 28 days of training. M5
          uses 12 hierarchy levels; this dataset has no store/category
          hierarchy, so an adapted 3-level version (total, demand class, SKU)
          is used and labelled as such in all reports.
"""
from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mape(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    """Return (MAPE in %, coverage = share of points with y > 0)."""
    y, yhat = np.asarray(y, float).ravel(), np.asarray(yhat, float).ravel()
    m = y > 0
    if not m.any():
        return float("nan"), 0.0
    return float(100 * np.mean(np.abs(y[m] - yhat[m]) / y[m])), float(m.mean())


def smape(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    den = np.abs(y) + np.abs(yhat)
    r = np.divide(2 * np.abs(y - yhat), den, out=np.zeros_like(den), where=den > 0)
    return float(100 * r.mean())


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    s = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / s) if s > 0 else float("nan")


def rmsse_scale(train: np.ndarray) -> np.ndarray:
    """Per-series RMSSE denominator from training history (n_series, T)."""
    train = np.atleast_2d(np.asarray(train, float))
    out = np.full(train.shape[0], np.nan)
    for i, x in enumerate(train):
        nz = np.flatnonzero(x)
        if len(nz) == 0:
            continue
        d = np.diff(x[nz[0]:])
        if len(d) and np.mean(d ** 2) > 0:
            out[i] = np.mean(d ** 2)
    return out


def rmsse(y: np.ndarray, yhat: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-series RMSSE; y/yhat shape (n_series, H)."""
    y, yhat = np.atleast_2d(y), np.atleast_2d(yhat)
    return np.sqrt(np.mean((y - yhat) ** 2, axis=1) / scale)


def _aggregate(groups: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    labels = np.unique(groups)
    return labels, [np.stack([a[groups == g].sum(axis=0) for g in labels]) for a in arrays]


def wrmsse(
    y: np.ndarray, yhat: np.ndarray, train: np.ndarray, train_revenue: np.ndarray, levels: dict[str, np.ndarray]
) -> tuple[float, dict[str, float]]:
    """Weighted RMSSE over hierarchy levels.

    Parameters
    ----------
    y, yhat : (n, H) actuals and forecasts for the bottom-level series.
    train : (n, T) training history of the bottom-level series.
    train_revenue : (n,) revenue of each bottom series in the last 28 training days.
    levels : mapping level name -> group label per bottom series. Use a constant
        array for the total level and ``np.arange(n)`` for the bottom level.

    Returns the overall score and the per-level contribution (before 1/L).
    """
    per_level: dict[str, float] = {}
    for name, grp in levels.items():
        _, (ya, fa, ta, ra) = _aggregate(np.asarray(grp), y, yhat, train, train_revenue[:, None])
        w = ra[:, 0] / ra[:, 0].sum() if ra.sum() > 0 else np.full(len(ra), 1 / len(ra))
        r = rmsse(ya, fa, rmsse_scale(ta))
        ok = np.isfinite(r)
        per_level[name] = float(np.sum(w[ok] * r[ok]) / w[ok].sum()) if ok.any() else float("nan")
    score = float(np.nanmean(list(per_level.values())))
    return score, per_level
