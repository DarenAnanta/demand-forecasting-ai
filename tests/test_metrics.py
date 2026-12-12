import numpy as np
import pytest

from src.evaluation import metrics as M


def test_basic_metrics():
    y, f = np.array([1.0, 2, 3, 4]), np.array([1.0, 3, 2, 6])
    assert M.mae(y, f) == pytest.approx(1.0)
    assert M.rmse(y, f) == pytest.approx(np.sqrt(6 / 4))
    assert M.wape(y, f) == pytest.approx(4 / 10)


def test_mape_skips_zero_actuals():
    mape, cov = M.mape(np.array([0.0, 2, 4]), np.array([5.0, 1, 4]))
    assert mape == pytest.approx(100 * (0.5 + 0) / 2)
    assert cov == pytest.approx(2 / 3)
    assert np.isnan(M.mape(np.zeros(3), np.ones(3))[0])


def test_smape_zero_zero_is_zero():
    assert M.smape(np.array([0.0, 0]), np.array([0.0, 0])) == 0
    assert M.smape(np.array([0.0]), np.array([1.0])) == pytest.approx(200)


def test_rmsse_scale_starts_at_first_nonzero():
    train = np.array([[0, 0, 0, 1, 3, 1, 3]], float)
    assert M.rmsse_scale(train)[0] == pytest.approx(4.0)   # diffs 2,-2,2
    assert np.isnan(M.rmsse_scale(np.zeros((1, 5)))[0])


def test_rmsse_naive_in_sample_equals_one():
    x = np.array([1.0, 3, 1, 3, 1, 3, 1])
    scale = M.rmsse_scale(x[None, :])
    y, f = np.array([[3.0]]), np.array([[1.0]])
    assert M.rmsse(y, f, scale)[0] == pytest.approx(1.0)


def test_wrmsse_bottom_level_equals_weighted_rmsse():
    rng = np.random.default_rng(0)
    train = rng.poisson(5, (4, 50)).astype(float)
    y = rng.poisson(5, (4, 7)).astype(float)
    f = y + rng.normal(0, 1, y.shape)
    rev = np.array([1.0, 2, 3, 4])
    score, per = M.wrmsse(y, f, train, rev, {"sku": np.arange(4)})
    r = M.rmsse(y, f, M.rmsse_scale(train))
    assert score == pytest.approx(np.sum(r * rev / rev.sum()))
    score2, per2 = M.wrmsse(y, f, train, rev, {"total": np.zeros(4), "sku": np.arange(4)})
    assert set(per2) == {"total", "sku"} and score2 == pytest.approx((per2["total"] + per2["sku"]) / 2)


def test_perfect_forecast_scores_zero():
    train = np.array([[1.0, 2, 3, 2, 1]])
    y = np.array([[2.0, 2, 2]])
    assert M.wrmsse(y, y, train, np.ones(1), {"sku": np.arange(1)})[0] == 0
