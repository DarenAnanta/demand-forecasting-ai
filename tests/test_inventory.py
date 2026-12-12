import numpy as np
import pytest

from src.inventory.policy import (
    InventoryParams,
    cumulative_errors,
    days_of_cover,
    empirical_fill_rate_ss,
    eoq,
    normal_fill_rate_ss,
    normal_loss,
    reorder_point,
    safety_stock,
    stockout_probability,
)
from src.inventory.service import recommend
from src.inventory.simulation import aggregate, evaluate, forecast_order_up_to, simulate, static_order_up_to


def test_formulas():
    p = InventoryParams(service_level=0.95)
    assert p.z == pytest.approx(1.6449, abs=1e-3)
    assert safety_stock(2.0, 9, p.z) == pytest.approx(p.z * 2 * 3)
    assert reorder_point(10, 2, 4, p.z) == pytest.approx(40 + p.z * 2 * 2)
    assert eoq(10, 50, 0.1) == pytest.approx(np.sqrt(2 * 10 * 50 / 0.1))
    assert stockout_probability(100, 100, 10) == pytest.approx(0.5)
    assert days_of_cover(20, 4) == pytest.approx(5)
    assert days_of_cover(5, 0) == np.inf and days_of_cover(0, 0) == 0


def test_params_validation():
    with pytest.raises(ValueError):
        InventoryParams(service_level=1.2)
    with pytest.raises(ValueError):
        InventoryParams(review_period_days=0)
    assert InventoryParams.from_dict({"lead_time_days": 5, "unknown": 1}).lead_time_days == 5


def test_simulation_conservation():
    rng = np.random.default_rng(1)
    d = rng.poisson(5, (3, 28)).astype(float)
    p = InventoryParams(lead_time_days=2, review_period_days=7)
    S = np.full((3, 28), 60.0)
    init = np.array([20.0, 0, 100])
    sim = simulate(d, S, init, p)
    np.testing.assert_allclose(sim.sales + sim.lost, d)
    received = sim.orders[:, : 28 - p.lead_time_days].sum(1)  # orders that arrived within horizon
    np.testing.assert_allclose(init + received - sim.sales.sum(1), sim.on_hand[:, -1])
    assert (sim.on_hand >= 0).all()
    assert np.isfinite(sim.order_up_to[:, ::7]).all() and np.isnan(sim.order_up_to[:, 1]).all()


def test_perfect_forecast_with_zero_lead_time_never_stocks_out():
    d = np.tile(np.array([5.0, 6, 4, 7, 3, 0, 2]), 4)[None, :]
    p = InventoryParams(lead_time_days=0, review_period_days=7, service_level=0.9)
    S = forecast_order_up_to(d, np.array([0.0]), p)
    sim = simulate(d, S, np.array([0.0]), p)
    assert sim.lost.sum() == 0
    k = aggregate(evaluate(sim, d, np.array([2.0]), p))
    assert k["fill_rate"] == 1.0 and k["stockout_cost"] == 0


def test_order_up_to_levels():
    p = InventoryParams(lead_time_days=3, review_period_days=7, service_level=0.95)
    F = np.ones((1, 28)) * 2
    S = forecast_order_up_to(F, np.array([1.5]), p)
    assert S[0, 0] == pytest.approx(20 + 1.5)
    B = static_order_up_to(np.array([2.0]), np.array([1.5]), 28, p)
    np.testing.assert_allclose(B, S)


def test_costs_computed():
    d = np.array([[10.0, 10, 10]])
    p = InventoryParams(lead_time_days=1, review_period_days=1, ordering_cost=10, stockout_penalty_ratio=1.0)
    sim = simulate(d, np.zeros((1, 3)), np.array([15.0]), p)
    k = evaluate(sim, d, np.array([4.0]), p)
    assert k["lost_units"][0] == 15 and k["stockout_cost"][0] == pytest.approx(60)
    assert k["ordering_cost"][0] == 0


def test_normal_fill_rate_safety_stock():
    assert normal_loss(0.0) == pytest.approx(0.398942, abs=1e-6)
    ss = normal_fill_rate_ss(np.array([10.0, 10.0, 0.0]), np.array([100.0, 20.0, 50.0]), 0.95)
    # expected shortage sigma*G(k) equals (1-beta)*cycle demand
    k = ss[:2] / 10
    np.testing.assert_allclose(10 * normal_loss(k), [5.0, 1.0], rtol=1e-6)
    assert ss[0] < ss[1] and ss[2] == 0  # larger cycles need less SS for the same fill rate


def test_empirical_fill_rate_safety_stock():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 10, (2, 20000))
    e[1] += 5  # forecast biased low by 5 units -> needs 5 more units of SS
    ss = empirical_fill_rate_ss(e, np.array([100.0, 100.0]), 0.95)
    ref = normal_fill_rate_ss(10.0, 100.0, 0.95)[0]
    assert ss[0] == pytest.approx(ref, abs=0.3)
    assert ss[1] - ss[0] == pytest.approx(5, abs=0.4)
    achieved = np.maximum(e[0] - ss[0], 0).mean()
    assert achieved == pytest.approx(5.0, rel=1e-3)
    # NaNs ignored, all-NaN rows -> NaN
    e2 = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan]])
    out = empirical_fill_rate_ss(e2, np.array([10.0, 10.0]), 0.9)
    assert np.isfinite(out[0]) and np.isnan(out[1])


def test_cumulative_errors():
    a = np.array([[1.0, 2, 3, 4]]); f = np.array([[0.0, 0, 1, 1]])
    np.testing.assert_allclose(cumulative_errors(a, f, 2), [[3, 4, 5]])


def test_recommend_service_outputs():
    hist = np.tile([5.0, 6, 4, 7, 3, 0, 2], 8)
    fc = np.tile([5.0, 6, 4, 7, 3, 0, 2], 4)
    rng = np.random.default_rng(3)
    past = [(fc + rng.normal(0, 1.5, 28).round(), fc) for _ in range(3)]
    for method in ("empirical", "normal"):
        r = recommend(hist, 2.5, fc, InventoryParams(), past, ss_method=method, current_inventory=10, actual=fc)
        assert r["ss_method"] == method and r["n_past_windows"] == 3
        assert r["recommended_order_qty"] == max(0, round(r["order_up_to_level"] - 10))
        assert 0 <= r["stockout_risk_lead_time"] <= 1
        assert set(r["simulation"]) == {"baseline", "forecast"}
        assert len(r["projected_stock_no_order"]) == 28
    with pytest.raises(ValueError):
        recommend(hist, 2.5, fc, InventoryParams(), past, ss_method="magic")
