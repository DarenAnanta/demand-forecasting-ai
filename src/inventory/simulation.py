"""Daily periodic-review (R, S) inventory simulation with lost sales.

Event order on day t: (1) receive orders due on t; (2) if t is a review day,
order S_t − inventory position; (3) serve demand from on-hand stock, unmet
demand is lost; (4) charge holding cost on end-of-day stock.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.inventory.policy import InventoryParams


@dataclass
class SimResult:
    on_hand: np.ndarray      # (n, H) end-of-day stock
    sales: np.ndarray        # (n, H) served demand
    lost: np.ndarray         # (n, H) unmet demand
    orders: np.ndarray       # (n, H) order quantity placed on day t
    order_up_to: np.ndarray  # (n, H) S_t on review days (NaN otherwise)


def simulate(demand: np.ndarray, order_up_to: np.ndarray, initial: np.ndarray, params: InventoryParams) -> SimResult:
    """Simulate n SKUs over H days. ``order_up_to`` is S_t (n, H), used on review days."""
    demand = np.atleast_2d(np.asarray(demand, float))
    n, H = demand.shape
    L, R = params.lead_time_days, params.review_period_days
    on_hand = np.asarray(initial, float).copy()
    pipeline = np.zeros((n, H + L + 1))
    oh, sales, lost, orders = (np.zeros((n, H)) for _ in range(4))
    S_used = np.full((n, H), np.nan)
    for t in range(H):
        on_hand += pipeline[:, t]
        if t % R == 0:
            ip = on_hand + pipeline[:, t + 1:].sum(axis=1)
            q = np.maximum(0.0, np.round(order_up_to[:, t] - ip))
            orders[:, t] = q
            S_used[:, t] = order_up_to[:, t]
            if L == 0:
                on_hand += q
            else:
                pipeline[:, t + L] += q
        served = np.minimum(on_hand, demand[:, t])
        sales[:, t], lost[:, t] = served, demand[:, t] - served
        on_hand -= served
        oh[:, t] = on_hand
    return SimResult(oh, sales, lost, orders, S_used)


def forecast_order_up_to(forecast: np.ndarray, ss: np.ndarray, params: InventoryParams) -> np.ndarray:
    """S_t = sum of the forecast over the protection interval starting at t + SS.

    ``ss`` is the per-SKU safety stock (any method). Days beyond the forecast
    horizon are filled with the mean of the last 7 forecast days (flat weekly
    extrapolation). S_t is floored at zero.
    """
    n, H = forecast.shape
    P = params.protection_days
    tail = forecast[:, -7:].mean(axis=1, keepdims=True)
    ext = np.concatenate([forecast, np.repeat(tail, P, axis=1)], axis=1)
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(ext, axis=1)], axis=1)
    expected = csum[:, P: P + H] - csum[:, :H]
    return np.maximum(expected + np.asarray(ss, float)[:, None], 0.0)


def static_order_up_to(mean_daily: np.ndarray, ss: np.ndarray, H: int, params: InventoryParams) -> np.ndarray:
    """Baseline without a forecast model: constant S = mu * (R + L) + SS from recent sales history."""
    S = np.maximum(np.asarray(mean_daily, float) * params.protection_days + np.asarray(ss, float), 0.0)
    return np.repeat(S[:, None], H, axis=1)


def evaluate(sim: SimResult, demand: np.ndarray, price: np.ndarray, params: InventoryParams) -> dict[str, np.ndarray]:
    """Per-SKU KPIs and costs (all costs use the assumed cost ratios)."""
    unit_cost = params.unit_cost_ratio * price
    h_day = params.holding_cost_rate_annual * unit_cost / 365.0
    holding = (sim.on_hand * h_day[:, None]).sum(axis=1)
    ordering = (sim.orders > 0).sum(axis=1) * params.ordering_cost
    stockout = sim.lost.sum(axis=1) * params.stockout_penalty_ratio * price
    dem = demand.sum(axis=1)
    mean_actual = demand.mean(axis=1)
    over_thr = params.overstock_cover_days * mean_actual
    overstock_days = (sim.on_hand > np.where(mean_actual > 0, over_thr, 0)[:, None]).mean(axis=1)
    demand_days = (demand > 0).sum(axis=1)
    return {
        "holding_cost": holding, "ordering_cost": ordering, "stockout_cost": stockout,
        "total_cost": holding + ordering + stockout,
        "demand_units": dem, "sold_units": sim.sales.sum(axis=1), "lost_units": sim.lost.sum(axis=1),
        "fill_rate": np.divide(sim.sales.sum(axis=1), dem, out=np.ones_like(dem), where=dem > 0),
        "stockout_day_rate": np.divide(((sim.lost > 0)).sum(axis=1), demand_days, out=np.zeros_like(dem), where=demand_days > 0),
        "avg_on_hand_units": sim.on_hand.mean(axis=1), "avg_inventory_value": (sim.on_hand * unit_cost[:, None]).mean(axis=1),
        "end_inventory_units": sim.on_hand[:, -1], "overstock_day_share": overstock_days,
        "n_orders": (sim.orders > 0).sum(axis=1).astype(float),
    }


def aggregate(kpi: dict[str, np.ndarray]) -> dict[str, float]:
    """Portfolio-level KPIs (unit-weighted fill rate, cost sums)."""
    dem = kpi["demand_units"].sum()
    return {
        "total_cost": float(kpi["total_cost"].sum()), "holding_cost": float(kpi["holding_cost"].sum()),
        "ordering_cost": float(kpi["ordering_cost"].sum()), "stockout_cost": float(kpi["stockout_cost"].sum()),
        "fill_rate": float(kpi["sold_units"].sum() / dem) if dem > 0 else 1.0,
        "lost_units": float(kpi["lost_units"].sum()),
        "stockout_day_rate_mean": float(kpi["stockout_day_rate"].mean()),
        "avg_inventory_value": float(kpi["avg_inventory_value"].sum()),
        "avg_on_hand_units": float(kpi["avg_on_hand_units"].sum()),
        "overstock_day_share_mean": float(kpi["overstock_day_share"].mean()),
        "n_orders": float(kpi["n_orders"].sum()),
    }
