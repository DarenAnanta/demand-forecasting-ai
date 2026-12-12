import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.models.baselines import MovingAverageForecaster, NaiveForecaster, SeasonalNaiveForecaster
from src.models.registry import MODEL_INFO, build_model
from src.models.tree_models import LightGBMForecaster, RandomForestForecaster, XGBoostForecaster
from src.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_naive(panel):
    h = panel.truncate(99)
    np.testing.assert_array_equal(NaiveForecaster().predict(h, 5), np.repeat(h.Y[:, -1:], 5, 1))


def test_seasonal_naive(panel):
    h = panel.truncate(99)
    f = SeasonalNaiveForecaster(7).predict(h, 10)
    np.testing.assert_array_equal(f[:, :7], h.Y[:, -7:])
    np.testing.assert_array_equal(f[:, 7:], h.Y[:, -7:-4])


def test_moving_average(panel):
    h = panel.truncate(99)
    f = MovingAverageForecaster(28).predict(h, 3)
    np.testing.assert_allclose(f[:, 0], h.Y[:, -28:].mean(1), rtol=1e-6)


def test_predict_rejects_bad_horizon(panel):
    with pytest.raises(ValueError):
        NaiveForecaster().predict(panel, 0)


@pytest.mark.parametrize("cls,params", [
    (LightGBMForecaster, {"n_estimators": 30, "verbose": -1, "objective": "tweedie"}),
    (XGBoostForecaster, {"n_estimators": 30, "objective": "reg:tweedie"}),
    (RandomForestForecaster, {"n_estimators": 20, "max_depth": 6}),
])
def test_global_tree_models(panel, cls, params):
    h = panel.truncate(150)
    m = cls(horizon=28, train_step=7, min_history=56, **params).fit(h)
    f = m.predict(h, 28)
    assert f.shape == (panel.n_skus, 28) and (f >= 0).all()
    # weekly closure on Saturdays should be learned: mean Saturday forecast well below weekday mean
    sat = np.array([d.dayofweek == 5 for d in h.future_dates(28)])
    assert f[:, sat].mean() < 0.5 * f[:, ~sat].mean()
    assert m.feature_importance()
    with pytest.raises(ValueError):
        m.predict(h, 40)


def test_unfitted_global_model_raises(panel):
    with pytest.raises(RuntimeError):
        LightGBMForecaster().predict(panel, 5)


def test_arima_small(panel):
    p = panel.select(list(panel.sku_ids[:3])).truncate(120)
    f = build_model("arima", load_config()).predict(p, 14)
    assert f.shape == (3, 14) and np.isfinite(f).all() and (f >= 0).all()


def test_registry_builds_all():
    cfg = load_config()
    for name in MODEL_INFO:
        assert build_model(name, cfg).name == name
    with pytest.raises(KeyError):
        build_model("prophet", cfg)


def test_lstm_in_subprocess():
    """LSTM is tested in a separate interpreter (torch/LightGBM OpenMP conflict, ISSUE-005)."""
    code = r"""
import sys, json, numpy as np
sys.path.insert(0, r'%s'); sys.path.insert(0, r'%s')
from conftest import make_panel
from src.models.lstm import LSTMForecaster
p = make_panel(n_skus=6, n_days=200)
h = p.truncate(170)
m = LSTMForecaster(horizon=28, input_window=28, hidden_size=8, epochs=2, batch_size=64).fit(h)
f = m.predict(h, 28)
print(json.dumps({"shape": list(f.shape), "nonneg": bool((f >= 0).all()), "epochs": len(m.history)}))
""" % (ROOT, ROOT / "tests")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res == {"shape": [6, 28], "nonneg": True, "epochs": res["epochs"]} and res["epochs"] >= 1
