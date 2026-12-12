"""Global gradient-boosting / random-forest models on origin-based features."""
from __future__ import annotations

import numpy as np

from src.data.panel import PanelData
from src.features.build import FEATURE_GROUPS, build_prediction_set, build_training_set, feature_columns
from src.models.base import Forecaster


class GlobalTreeForecaster(Forecaster):
    """One model for all SKUs and horizons (direct strategy, horizon as feature)."""

    is_global = True

    def __init__(self, horizon: int = 28, train_step: int = 7, min_history: int = 56, seed: int = 42,
                 calendar_aware: bool = True, drop_features: list[str] | None = None, **params) -> None:
        super().__init__(calendar_aware=calendar_aware, **params)
        self.horizon, self.train_step, self.min_history, self.seed = horizon, train_step, min_history, seed
        unknown = set(drop_features or []) - set(FEATURE_GROUPS)
        if unknown:
            raise KeyError(f"Unknown feature groups {sorted(unknown)}; available: {sorted(FEATURE_GROUPS)}")
        self.drop_features = list(drop_features or [])
        self.model = None
        self.features: list[str] = []
        self.n_train_rows = 0

    def _make_estimator(self):
        raise NotImplementedError

    def fit(self, hist: PanelData) -> "GlobalTreeForecaster":
        train = build_training_set(hist, self.horizon, self.train_step, self.min_history)
        dropped = {c for g in self.drop_features for c in FEATURE_GROUPS[g]}
        self.features = [c for c in feature_columns(train) if c not in dropped]
        self.n_train_rows = len(train)
        self.model = self._make_estimator()
        X = train[self.features].to_numpy(np.float32)
        self.model.fit(self._prepare(X), train["target"].to_numpy(np.float32))
        return self

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        return X

    @property
    def run_params(self) -> dict:
        return {**super().run_params, "drop_features": self.drop_features, "train_step": self.train_step,
                "min_history": self.min_history}

    def _predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError(f"{self.name} is not fitted")
        if horizon > self.horizon:
            raise ValueError(f"{self.name} trained for horizon <= {self.horizon}")
        X = build_prediction_set(hist, horizon)
        pred = self.model.predict(self._prepare(X[self.features].to_numpy(np.float32)))
        # rows are ordered by horizon then SKU
        return pred.reshape(horizon, hist.n_skus).T

    def feature_importance(self) -> dict[str, float]:
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return {}
        imp = np.asarray(imp, float)
        imp = imp / imp.sum() if imp.sum() > 0 else imp
        return dict(sorted(zip(self.features, imp.tolist()), key=lambda kv: -kv[1]))


class RandomForestForecaster(GlobalTreeForecaster):
    name = "random_forest"

    def _make_estimator(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(random_state=self.seed, **self.params)

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num(X, nan=-1.0)  # sklearn RF does not accept NaN in all versions


class XGBoostForecaster(GlobalTreeForecaster):
    name = "xgboost"

    def _make_estimator(self):
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=self.seed, tree_method="hist", **self.params)


class LightGBMForecaster(GlobalTreeForecaster):
    name = "lightgbm"

    def _make_estimator(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(random_state=self.seed, **self.params)
