import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.models.baselines import MovingAverageForecaster, NaiveForecaster, SeasonalNaiveForecaster
from src.models.registry import ABLATIONS, MODEL_INFO, build_model
from src.models.tree_models import LightGBMForecaster, RandomForestForecaster, XGBoostForecaster
from src.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _sat(h, n):
    return np.array([d.dayofweek == 5 for d in h.future_dates(n)])


def test_naive_calendar_aware_uses_last_open_day(panel):
    h = panel.truncate(96)                       # day 96 is a Saturday (closed)
    assert h.dates[-1].dayofweek == 5
    f = NaiveForecaster().predict(h, 7)
    sat = _sat(h, 7)
    np.testing.assert_array_equal(f[:, ~sat], np.repeat(h.Y[:, 95:96], (~sat).sum(), 1))  # Friday's value
    assert (f[:, sat] == 0).all()
    raw = NaiveForecaster(calendar_aware=False).predict(h, 7)
    assert (raw == 0).all()                      # textbook naive repeats the closed Saturday


def test_seasonal_naive(panel):
    h = panel.truncate(99)
    f = SeasonalNaiveForecaster(7).predict(h, 10)
    np.testing.assert_array_equal(f[:, :7], h.Y[:, -7:])
    np.testing.assert_array_equal(f[:, 7:], h.Y[:, -7:-4])


def test_seasonal_naive_skips_closed_reference_day(panel):
    h = panel.truncate(99)
    h.shop_total = h.shop_total.copy()
    ref = h.n_days - 7                           # reference day for h=1
    h.shop_total[ref] = 0.0                      # pretend it was a holiday
    f = SeasonalNaiveForecaster(7).predict(h, 1)
    np.testing.assert_array_equal(f[:, 0], h.Y[:, ref - 7])


def test_moving_average_uses_open_days_only(panel):
    h = panel.truncate(99)
    f = MovingAverageForecaster(28).predict(h, 7)
    is_open = h.shop_total[-28:] > 0
    sat = _sat(h, 7)
    np.testing.assert_allclose(f[:, ~sat][:, 0], h.Y[:, -28:][:, is_open].mean(1), rtol=1e-6)
    assert (f[:, sat] == 0).all()
    raw = MovingAverageForecaster(28, calendar_aware=False).predict(h, 7)
    np.testing.assert_allclose(raw[:, 0], h.Y[:, -28:].mean(1), rtol=1e-6)
    # calendar-aware MA keeps the weekly volume: open-day mean x open days ~= raw mean x 7 days
    np.testing.assert_allclose(f.sum(1), raw.sum(1), rtol=1e-5)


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
    assert (f[:, sat] == 0).all()               # operating calendar applied to every model
    assert m.feature_importance()
    with pytest.raises(ValueError):
        m.predict(h, 40)


def test_tree_feature_group_ablation(panel):
    h = panel.truncate(150)
    m = LightGBMForecaster(n_estimators=20, verbose=-1, drop_features=["price", "calendar"], calendar_aware=False).fit(h)
    assert not {"price_28", "price_ratio_112", "dow", "is_closed"} & set(m.features)
    assert "lag_1" in m.features and m.run_params["drop_features"] == ["price", "calendar"]
    with pytest.raises(KeyError):
        LightGBMForecaster(drop_features=["nope"])


def test_unfitted_global_model_raises(panel):
    with pytest.raises(RuntimeError):
        LightGBMForecaster().predict(panel, 5)


def test_arima_small(panel):
    p = panel.select(list(panel.sku_ids[:3])).truncate(120)
    cfg = load_config()
    f = build_model("arima", cfg).predict(p, 14)
    assert f.shape == (3, 14) and np.isfinite(f).all() and (f >= 0).all()
    assert (f[:, _sat(p, 14)] == 0).all() and (f[:, ~_sat(p, 14)] > 0).any()
    raw = build_model("arima_nocal", cfg).predict(p, 14)
    assert raw.shape == (3, 14) and np.isfinite(raw).all()


def test_registry_builds_all():
    cfg = load_config()
    for name in MODEL_INFO:
        base = ABLATIONS.get(name, (name, {}))[0]
        m = build_model(name, cfg)
        assert m.name == base
        assert m.calendar_aware == (name not in {"naive_nocal", "moving_average_nocal", "arima_nocal", "lightgbm_no_calendar"})
    assert build_model("lightgbm", cfg, {"num_leaves": 7}).params["num_leaves"] == 7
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
m = LSTMForecaster(horizon=28, input_window=28, hidden_size=8, epochs=3, batch_size=64).fit(h)
f = m.predict(h, 28)
sat = np.array([d.dayofweek == 5 for d in h.future_dates(28)])
phases = sorted({r["phase"] for r in m.history})
print(json.dumps({"shape": list(f.shape), "nonneg": bool((f >= 0).all()), "sat_zero": bool((f[:, sat] == 0).all()),
                  "phases": phases, "best_epoch": m.best_epoch}))
""" % (ROOT, ROOT / "tests")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["shape"] == [6, 28] and res["nonneg"] and res["sat_zero"]
    assert res["phases"] == ["early_stopping", "refit"] and res["best_epoch"] >= 1
