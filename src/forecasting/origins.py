"""Forecast-origin bookkeeping for rolling-origin evaluation."""
from __future__ import annotations


def backtest_origins(n_days: int, horizon: int, n_origins: int, step: int) -> list[int]:
    """Return origin day-indices (last observed day) for rolling-origin evaluation.

    The last origin leaves exactly ``horizon`` days for the final test window;
    earlier origins are spaced ``step`` days apart. Example with n_days=373,
    horizon=28, n_origins=3, step=28 -> [288, 316, 344].
    """
    last = n_days - 1 - horizon
    origins = [last - step * k for k in range(n_origins)][::-1]
    if origins[0] < 0:
        raise ValueError("Not enough history for the requested origins")
    return origins
