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


# --- statistical comparison (src/evaluation/stats.py) -------------------------
from src.evaluation import stats as S  # noqa: E402


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    e = rng.normal(size=300)
    la, lb = (0.5 * e) ** 2, (e + rng.normal(scale=0.5, size=300)) ** 2
    r = S.diebold_mariano(la, lb, lag=5)
    assert r["dm_stat"] < -3 and r["p_value"] < 1e-3 and r["mean_diff"] < 0
    same = S.diebold_mariano(la, la)
    assert same["p_value"] == 1.0
    # symmetric
    assert S.diebold_mariano(lb, la, lag=5)["dm_stat"] == pytest.approx(-r["dm_stat"])


def test_holm_adjustment():
    adj = S.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])
    assert (S.holm([0.5, 0.9]) <= 1).all()


def test_wrmsse_from_counts_matches_reference():
    rng = np.random.default_rng(1)
    n, T, H = 30, 80, 14
    train = rng.poisson(5, (n, T)).astype(float)
    y = rng.poisson(5, (n, H)).astype(float)
    f = y + rng.normal(0, 1, (n, H))
    rev = rng.uniform(1, 10, n)
    groups = {"total": np.zeros(n, int), "cls": np.arange(n) % 3, "sku": np.arange(n)}
    ref, _ = M.wrmsse(y, f, train, rev, groups)
    got = S.wrmsse_from_counts(np.ones(n), y, f, train, rev, [S.onehot(g) for g in groups.values()])
    assert got == pytest.approx(ref, rel=1e-9)


def test_ljung_box():
    rng = np.random.default_rng(2)
    assert S.ljung_box_p(rng.normal(size=200)) > 0.01
    assert S.ljung_box_p(np.sin(np.arange(200) * 2 * np.pi / 7)) < 1e-6


def test_wilcoxon_vs_direction_and_effect_size():
    """rank_biserial < 0 and direction 'better' when the model has lower RMSSE on every SKU (and the reverse)."""
    import pandas as pd

    from src.evaluation.report import wilcoxon_vs

    rng = np.random.default_rng(0)
    ref = rng.uniform(0.5, 1.5, 200)
    rows = [{"sku": f"s{i}", "origin": 0, "model": "ref", "RMSSE": r} for i, r in enumerate(ref)]
    rows += [{"sku": f"s{i}", "origin": 0, "model": "good", "RMSSE": r * 0.8} for i, r in enumerate(ref)]
    rows += [{"sku": f"s{i}", "origin": 0, "model": "bad", "RMSSE": r * 1.3} for i, r in enumerate(ref)]
    out = wilcoxon_vs(pd.DataFrame(rows), "ref", 0).set_index("model")
    assert out.loc["good", "rank_biserial"] == -1.0 and out.loc["good", "direction"] == "better"
    assert out.loc["bad", "rank_biserial"] == 1.0 and out.loc["bad", "direction"] == "worse"
