"""Model factory: build any forecaster from its name and the project config.

Main models are compared in the headline tables. Ablation variants change
exactly one aspect of a main model (DECISION_LOG D-023):

* ``*_nocal``               — the same baseline without the operating calendar
  (textbook version on the raw calendar-day series);
* ``lightgbm_no_calendar``  — LightGBM without any calendar feature and without
  the closed-day mask (history-derived features only);
* ``lightgbm_no_price`` / ``lightgbm_no_same_weekday`` — feature-group ablations.
"""
from __future__ import annotations

from typing import Any

from src.models.arima import ArimaForecaster
from src.models.base import Forecaster
from src.models.baselines import MovingAverageForecaster, NaiveForecaster, SeasonalNaiveForecaster
from src.models.lstm import LSTMForecaster
from src.models.tree_models import LightGBMForecaster, RandomForestForecaster, XGBoostForecaster

# Models that import PyTorch must run in a separate process from LightGBM/XGBoost
# because the two bundle incompatible OpenMP runtimes on macOS (ISSUE-005).
TORCH_MODELS = {"lstm"}

MODEL_INFO: dict[str, dict[str, str]] = {
    "naive": {"family": "baseline", "label": "Naive"},
    "seasonal_naive": {"family": "baseline", "label": "Seasonal Naive (7)"},
    "moving_average": {"family": "baseline", "label": "Moving Average"},
    "arima": {"family": "statistical", "label": "AutoARIMA"},
    "random_forest": {"family": "machine_learning", "label": "Random Forest"},
    "xgboost": {"family": "machine_learning", "label": "XGBoost"},
    "lightgbm": {"family": "machine_learning", "label": "LightGBM"},
    "lstm": {"family": "deep_learning", "label": "LSTM"},
    # ablation variants
    "naive_nocal": {"family": "ablation", "label": "Naive (no calendar)"},
    "moving_average_nocal": {"family": "ablation", "label": "Moving Average (no calendar)"},
    "arima_nocal": {"family": "ablation", "label": "AutoARIMA (no calendar)"},
    "lightgbm_no_calendar": {"family": "ablation", "label": "LightGBM (no calendar info)"},
    "lightgbm_no_price": {"family": "ablation", "label": "LightGBM (no price features)"},
    "lightgbm_no_same_weekday": {"family": "ablation", "label": "LightGBM (no same-weekday lags)"},
}

ABLATIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "naive_nocal": ("naive", {"calendar_aware": False}),
    "moving_average_nocal": ("moving_average", {"calendar_aware": False}),
    "arima_nocal": ("arima", {"calendar_aware": False}),
    "lightgbm_no_calendar": ("lightgbm", {"calendar_aware": False, "drop_features": ["calendar"]}),
    "lightgbm_no_price": ("lightgbm", {"drop_features": ["price"]}),
    "lightgbm_no_same_weekday": ("lightgbm", {"drop_features": ["same_weekday"]}),
}

MAIN_MODELS = [m for m, i in MODEL_INFO.items() if i["family"] != "ablation"]


def model_label(name: str) -> str:
    return MODEL_INFO.get(name, {"label": name})["label"]


def build_model(name: str, cfg: dict[str, Any], overrides: dict[str, Any] | None = None) -> Forecaster:
    """Instantiate a model with parameters from ``cfg['models'][base_name]`` plus ``overrides``."""
    base, extra = ABLATIONS.get(name, (name, {}))
    params = dict(cfg.get("models", {}).get(base, {}) or {}) | extra | dict(overrides or {})
    e = cfg["experiment"]
    common = {"horizon": e["horizon"], "train_step": e["train_origin_step"], "min_history": e["min_history"], "seed": cfg["seed"]}
    if base == "naive":
        return NaiveForecaster(**params)
    if base == "seasonal_naive":
        return SeasonalNaiveForecaster(**params)
    if base == "moving_average":
        return MovingAverageForecaster(**params)
    if base == "arima":
        return ArimaForecaster(**params)
    if base == "random_forest":
        return RandomForestForecaster(**common, **params)
    if base == "xgboost":
        return XGBoostForecaster(**common, **params)
    if base == "lightgbm":
        return LightGBMForecaster(**common, **params)
    if base == "lstm":
        return LSTMForecaster(horizon=e["horizon"], seed=cfg["seed"], **params)
    raise KeyError(f"Unknown model '{name}'. Available: {sorted(MODEL_INFO)}")
