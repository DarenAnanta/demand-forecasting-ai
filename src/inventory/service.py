"""Single-SKU inventory recommendation used by the API and the dashboard.

Every number returned is derived from (a) the SKU's sales history, (b) a
forecast produced by a trained model and (c) that model's out-of-sample errors
in earlier backtest windows. Cost parameters are user-configurable
ASSUMPTIONS (configs/inventory.yaml) - the dataset contains no inventory data.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.inventory.policy import (
    InventoryParams,
    cumulative_errors,
    days_of_cover,
    empirical_fill_rate_ss,
    eoq,
    normal_fill_rate_ss,
    reorder_point,
    stockout_probability,
)
from src.inventory.simulation import aggregate, evaluate, forecast_order_up_to, simulate, static_order_up_to

SS_METHODS = ("empirical", "normal")


def _past_error_stats(past: list[tuple[np.ndarray, np.ndarray]], p: int) -> tuple[float, np.ndarray]:
    """Daily RMSE and p-day cumulative errors from earlier windows [(actual, forecast), ...]."""
    if not past:
        return float("nan"), np.empty((1, 0))
    daily = np.concatenate([np.asarray(a, float) - np.asarray(f, float) for a, f in past])
    cum = [cumulative_errors(np.asarray(a, float)[None, :], np.asarray(f, float)[None, :], p)[0] for a, f in past if len(a) >= p]
    return float(np.sqrt(np.mean(daily ** 2))), (np.concatenate(cum)[None, :] if cum else np.empty((1, 0)))


def recommend(
    history: np.ndarray, price: float, forecast: np.ndarray, params: InventoryParams,
    past_windows: list[tuple[np.ndarray, np.ndarray]], ss_method: str = "empirical",
    current_inventory: float | None = None, actual: np.ndarray | None = None,
) -> dict[str, Any]:
    """Policy parameters, risks and (if actuals are given) a simulation for one SKU.

    Parameters
    ----------
    history : daily demand before the forecast origin (>= 28 days used).
    price : representative selling price (GBP) for the cost assumptions.
    forecast : (H,) daily point forecast from a trained model.
    past_windows : [(actual, forecast), ...] of the same model in earlier
        backtest windows (out-of-sample errors only).
    ss_method : "empirical" (distribution-free) or "normal".
    current_inventory : on-hand stock at the origin; default
        ``initial_cover_days`` x mean recent demand.
    actual : (H,) realised demand - enables the policy simulation.
    """
    if ss_method not in SS_METHODS:
        raise ValueError(f"ss_method must be one of {SS_METHODS}")
    history = np.asarray(history, float)[-28:]
    forecast = np.asarray(forecast, float)
    H, L, R, P, z, beta = len(forecast), params.lead_time_days, params.review_period_days, params.protection_days, params.z, params.service_level
    mu_hist, sd_hist = float(history.mean()), float(history.std())
    mu_fc = float(forecast.mean())
    cycle_demand = mu_fc * R
    inv = float(current_inventory) if current_inventory is not None else params.initial_cover_days * mu_hist
    unit_cost = params.unit_cost_ratio * price
    h_day = params.holding_cost_rate_annual * unit_cost / 365

    sigma_daily, cum_err = _past_error_stats(past_windows, P)
    if not np.isfinite(sigma_daily):  # no past windows (should not happen with the shipped artifacts)
        sigma_daily = sd_hist
    ss_normal = float(normal_fill_rate_ss(sigma_daily * np.sqrt(P), cycle_demand, beta)[0])
    ss_emp = float(empirical_fill_rate_ss(cum_err, cycle_demand, beta)[0]) if cum_err.size else float("nan")
    used = ss_method if (ss_method == "normal" or np.isfinite(ss_emp)) else "normal"
    ss = ss_emp if used == "empirical" else ss_normal
    S0 = float(forecast_order_up_to(forecast[None, :], np.array([ss]), params)[0, 0])

    # stockout risk during the lead time if nothing is ordered now
    lead_fc = float(forecast[:L].sum()) if L > 0 else 0.0
    _, lead_err = _past_error_stats(past_windows, max(L, 1))
    if used == "empirical" and lead_err.size:
        risk_lead = float(np.mean(lead_err[0] > inv - lead_fc))
    else:
        risk_lead = float(stockout_probability(inv, lead_fc, sigma_daily * np.sqrt(max(L, 1))))
    base_ss = float(normal_fill_rate_ss(sd_hist * np.sqrt(P), mu_hist * R, beta)[0])

    out: dict[str, Any] = {
        "assumptions": params.to_dict() | {"z_cycle_service": z, "unit_cost": unit_cost, "holding_cost_per_unit_day": h_day},
        "forecast_total": float(forecast.sum()), "forecast_mean_daily": mu_fc,
        "sigma_forecast_daily": sigma_daily, "n_past_windows": len(past_windows), "n_error_samples": int(cum_err.size),
        "ss_method": used,
        "safety_stock": ss, "safety_stock_normal": ss_normal, "safety_stock_empirical": ss_emp if np.isfinite(ss_emp) else None,
        "order_up_to_level": S0,
        "recommended_order_qty": float(max(0.0, round(S0 - inv))),
        "reorder_point": float(reorder_point(mu_fc, sigma_daily, L, z)),  # continuous-review reference
        "eoq": float(eoq(mu_fc, params.ordering_cost, h_day)),
        "current_inventory": inv,
        "stockout_risk_lead_time": risk_lead,
        "stockout_risk_horizon": float(stockout_probability(inv, forecast.sum(), sigma_daily * np.sqrt(H))),
        "days_of_cover": float(days_of_cover(inv, mu_fc)),
        "overstock_flag": bool(days_of_cover(inv, mu_fc) > params.overstock_cover_days),
        "projected_stock_no_order": (inv - np.cumsum(forecast)).tolist(),
        "baseline": {"mean_daily": mu_hist, "sd_daily": sd_hist, "safety_stock": base_ss,
                     "order_up_to_level": float(max(mu_hist * P + base_ss, 0.0))},
    }
    if actual is not None:
        actual = np.asarray(actual, float)[None, :H]
        price_arr, init = np.array([price]), np.array([inv])
        sims = {}
        for name, S in {"baseline": static_order_up_to(np.array([mu_hist]), np.array([base_ss]), H, params),
                        "forecast": forecast_order_up_to(forecast[None, :], np.array([ss]), params)}.items():
            sim = simulate(actual, S, init, params)
            sims[name] = {"kpi": aggregate(evaluate(sim, actual, price_arr, params)),
                          "on_hand": sim.on_hand[0].tolist(), "orders": sim.orders[0].tolist(), "lost": sim.lost[0].tolist()}
        out["simulation"] = sims
    return out
