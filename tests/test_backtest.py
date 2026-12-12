import numpy as np

from src.data.panel import PanelData
from src.forecasting.backtest import run_backtest
from src.models.base import Forecaster
from src.models.baselines import NaiveForecaster


class SpyModel(Forecaster):
    """Records the history length it receives to prove truncation."""

    name = "spy"
    seen: list[int] = []

    def fit(self, hist: PanelData):
        SpyModel.seen.append(hist.n_days)
        return self

    def _predict(self, hist, horizon):
        SpyModel.seen.append(hist.n_days)
        return np.zeros((hist.n_skus, horizon))


def test_models_only_see_history_up_to_origin(panel):
    SpyModel.seen = []
    groups = {"total": np.zeros(panel.n_skus), "sku": np.arange(panel.n_skus)}
    res = run_backtest(panel, lambda n: SpyModel() if n == "spy" else NaiveForecaster(), ["spy", "naive"], [100, 128], 28, groups)
    assert SpyModel.seen == [101, 101, 129, 129]
    p = res.predictions
    assert len(p) == 2 * 2 * panel.n_skus * 28
    first = p[(p.model == "naive") & (p.origin == 100) & (p.sku == panel.sku_ids[0])]
    np.testing.assert_array_equal(first.y.to_numpy(), panel.Y[0, 101:129])
    assert all("WRMSSE" in r["metrics"] for r in res.runs)
