"""Single-SKU inventory recommendation used by the API/dashboard."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.inventory.policy import InventoryParams, days_of_cover, eoq, reorder_point, safety_stock, stockout_probability
from src.inventory.simulation import aggregate, evaluate, forecast_order_up_to, simulate, static_order_up_to


def recommend(
    history: np.ndarray, price: float, forecast: np.ndarray, sigma_forecast: float, params: InventoryParams,
    current_inventory: float | None = None, actual: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute policy parameters, risks and (if actuals are given) a simulation.

    Parameters
    ----------
    history : recent daily demand before the forecast origin (≥ 28 days).
    price : representative selling price (GBP) used for cost assumptions.
    forecast : (H,) daily point forecast.
    sigma_forecast : daily forecast-error standard deviation (out-of-sample RMSE).
    current_inventory : on-hand stock at the origin; defaults to
        ``initial_cover_days`` × mean recent demand.
    actual : (H,) realised demand, enables the policy simulation.
    """
    history = np.asarray(history, float)[-28:]
    forecast = np.asarray(forecast, float)
    H, L, P, z = len(forecast), params.lead_time_days, params.protection_days, params.z
    mu_hist, sd_hist = float(history.mean()), float(history.std())
    mu_fc = float(forecast.mean())
    inv = float(current_inventory) if current_inventory is not None else params.initial_cover_days * mu_hist
    unit_cost = params.unit_cost_ratio * price
    h_day = params.holding_cost_rate_annual * unit_cost / 365

    ss = float(safety_stock(sigma_forecast, P, z))
    S0 = float(forecast_order_up_to(forecast[None, :], np.array([sigma_forecast]), params)[0, 0])
    lead_demand = float(forecast[:L].sum()) if L > 0 else 0.0
    out: dict[str, Any] = {
        "assumptions": params.to_dict() | {"z": z, "unit_cost": unit_cost, "holding_cost_per_unit_day": h_day},
        "forecast_total": float(forecast.sum()), "forecast_mean_daily": mu_fc,
        "sigma_forecast_daily": float(sigma_forecast),
        "safety_stock": ss,  # protection interval R + L (periodic review)
        "safety_stock_lead_time": float(safety_stock(sigma_forecast, L, z)),  # used by the continuous-review ROP
        "reorder_point": float(reorder_point(mu_fc, sigma_forecast, L, z)),
        "order_up_to_level": S0,
        "recommended_order_qty": float(max(0.0, round(S0 - inv))),
        "eoq": float(eoq(mu_fc, params.ordering_cost, h_day)),
        "current_inventory": inv,
        "stockout_risk_lead_time": float(stockout_probability(inv, lead_demand, sigma_forecast * np.sqrt(max(L, 1)))),
        "stockout_risk_horizon": float(stockout_probability(inv, forecast.sum(), sigma_forecast * np.sqrt(H))),
        "days_of_cover": float(days_of_cover(inv, mu_fc)),
        "overstock_flag": bool(days_of_cover(inv, mu_fc) > params.overstock_cover_days),
        "projected_stock_no_order": (inv - np.cumsum(forecast)).tolist(),
        "baseline": {"mean_daily": mu_hist, "sd_daily": sd_hist,
                     "safety_stock": float(safety_stock(sd_hist, P, z)),
                     "order_up_to_level": float(mu_hist * P + safety_stock(sd_hist, P, z))},
    }
    if actual is not None:
        actual = np.asarray(actual, float)[None, :H]
        price_arr = np.array([price])
        init = np.array([inv])
        sims = {}
        for name, S in {"baseline": static_order_up_to(np.array([mu_hist]), np.array([sd_hist]), H, params),
                        "forecast": forecast_order_up_to(forecast[None, :], np.array([sigma_forecast]), params)}.items():
            sim = simulate(actual, S, init, params)
            sims[name] = {"kpi": aggregate(evaluate(sim, actual, price_arr, params)),
                          "on_hand": sim.on_hand[0].tolist(), "orders": sim.orders[0].tolist(), "lost": sim.lost[0].tolist()}
        out["simulation"] = sims
    return out
