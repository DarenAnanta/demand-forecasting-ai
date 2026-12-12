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


def split_origins(n_days: int, ecfg: dict) -> dict[str, list[int]]:
    """Split rolling origins into validation (tuning) and test (final evaluation) origins.

    All origins are spaced ``origin_step`` days apart and the last one leaves
    exactly ``horizon`` days. The first ``n_validation_origins`` are used only for
    hyperparameter tuning and as forecast-error history for the inventory policy;
    the remaining ``n_test_origins`` form the untouched test windows.
    """
    n_val, n_test = int(ecfg["n_validation_origins"]), int(ecfg["n_test_origins"])
    allo = backtest_origins(n_days, ecfg["horizon"], n_val + n_test, ecfg["origin_step"])
    return {"validation": allo[:n_val], "test": allo[n_val:]}
