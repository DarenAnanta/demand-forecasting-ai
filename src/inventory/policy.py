"""Inventory formulas (Silver, Pyke & Thomas, 2017).

All quantities are in units per day unless stated otherwise.

Service target (v2, DECISION_LOG D-027): ``service_level`` is the target
**fill rate** (share of demand served from stock), the KPI that the simulation
reports. For a periodic-review (R, S) policy the safety stock is chosen so
that the expected shortage per review cycle equals (1 - beta) * E[demand per
cycle] (the loss-function method):

* ``normal_fill_rate_ss`` - forecast errors over the protection interval are
  normal with standard deviation sigma_P (standard normal loss function G(k));
* ``empirical_fill_rate_ss`` - distribution-free: the shortage is evaluated on
  the empirical cumulative forecast errors observed in earlier backtest windows
  (captures bias, skewness and autocorrelation of lumpy demand).

``safety_stock``/``reorder_point`` with ``z`` (cycle service level) are kept as
the textbook continuous-review reference shown in the dashboard.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
from scipy.stats import norm


@dataclass
class InventoryParams:
    """Simulation assumptions (see configs/inventory.yaml — none come from the dataset)."""

    lead_time_days: int = 3
    review_period_days: int = 7
    service_level: float = 0.95          # target fill rate (beta)
    unit_cost_ratio: float = 0.6
    holding_cost_rate_annual: float = 0.25
    ordering_cost: float = 15.0
    stockout_penalty_ratio: float = 0.5
    initial_cover_days: float = 7.0
    overstock_cover_days: float = 21.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InventoryParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def __post_init__(self) -> None:
        if not 0.5 <= self.service_level < 1:
            raise ValueError("service_level must be in [0.5, 1)")
        if self.lead_time_days < 0 or self.review_period_days < 1:
            raise ValueError("lead_time_days >= 0 and review_period_days >= 1 required")
        if min(self.unit_cost_ratio, self.holding_cost_rate_annual, self.ordering_cost, self.stockout_penalty_ratio) < 0:
            raise ValueError("cost parameters must be non-negative")

    @property
    def z(self) -> float:
        return float(norm.ppf(self.service_level))

    @property
    def protection_days(self) -> int:
        return self.lead_time_days + self.review_period_days

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def safety_stock(sigma_daily: np.ndarray | float, protection_days: int, z: float) -> np.ndarray:
    """SS = z · σ_daily · sqrt(protection days) (i.i.d. daily errors)."""
    return z * np.asarray(sigma_daily, float) * np.sqrt(protection_days)


def reorder_point(mean_daily: np.ndarray | float, sigma_daily: np.ndarray | float, lead_time: int, z: float) -> np.ndarray:
    """Continuous-review ROP = μ·L + z·σ·sqrt(L)."""
    return np.asarray(mean_daily, float) * lead_time + safety_stock(sigma_daily, lead_time, z)


def eoq(mean_daily: np.ndarray | float, ordering_cost: float, holding_cost_per_unit_day: np.ndarray | float) -> np.ndarray:
    """Economic order quantity sqrt(2·D·K / h) with D and h on a daily basis."""
    h = np.asarray(holding_cost_per_unit_day, float)
    d = np.asarray(mean_daily, float)
    return np.sqrt(np.divide(2 * d * ordering_cost, h, out=np.zeros_like(d * h), where=h > 0))


def stockout_probability(on_hand: np.ndarray | float, mean_demand: np.ndarray | float, sigma_demand: np.ndarray | float) -> np.ndarray:
    """P(demand over the period > on_hand) under a normal approximation."""
    s = np.maximum(np.asarray(sigma_demand, float), 1e-9)
    return 1 - norm.cdf((np.asarray(on_hand, float) - np.asarray(mean_demand, float)) / s)


def days_of_cover(on_hand: np.ndarray | float, mean_daily: np.ndarray | float) -> np.ndarray:
    """On-hand stock divided by mean daily demand (inf if demand is 0 and stock > 0)."""
    oh, m = np.broadcast_arrays(np.asarray(on_hand, float), np.asarray(mean_daily, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(m > 0, oh / np.where(m > 0, m, 1.0), np.where(oh > 0, np.inf, 0.0))
    return out


def normal_loss(k: np.ndarray) -> np.ndarray:
    """Standard normal loss function G(k) = phi(k) - k (1 - Phi(k))."""
    k = np.asarray(k, float)
    return norm.pdf(k) - k * norm.sf(k)


def _bisect(f, lo: np.ndarray, hi: np.ndarray, iters: int = 60) -> np.ndarray:
    """Vectorised bisection for a function that is decreasing in its argument."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_much_shortage = f(mid) > 0
        lo = np.where(too_much_shortage, mid, lo)
        hi = np.where(too_much_shortage, hi, mid)
    return 0.5 * (lo + hi)


def normal_fill_rate_ss(sigma_p: np.ndarray | float, cycle_demand: np.ndarray | float, fill_rate: float) -> np.ndarray:
    """Safety stock k * sigma_P with sigma_P * G(k) = (1 - beta) * E[cycle demand]."""
    sp = np.atleast_1d(np.asarray(sigma_p, float))
    target = (1 - fill_rate) * np.atleast_1d(np.asarray(cycle_demand, float))
    sp_safe = np.where(sp > 0, sp, 1.0)
    k = _bisect(lambda kk: sp_safe * normal_loss(kk) - target, np.full_like(sp, -4.0), np.full_like(sp, 6.0))
    return np.where(sp > 0, k * sp, 0.0)


def cumulative_errors(actual: np.ndarray, forecast: np.ndarray, p: int) -> np.ndarray:
    """All p-day cumulative forecast errors (actual - forecast) inside a window, shape (n, H - p + 1)."""
    a = np.cumsum(np.pad(np.asarray(actual, float), ((0, 0), (1, 0))), axis=1)
    f = np.cumsum(np.pad(np.asarray(forecast, float), ((0, 0), (1, 0))), axis=1)
    return (a[:, p:] - a[:, :-p]) - (f[:, p:] - f[:, :-p])


def empirical_fill_rate_ss(errors: np.ndarray, cycle_demand: np.ndarray | float, fill_rate: float) -> np.ndarray:
    """Distribution-free safety stock: mean((e - SS)+) = (1 - beta) * E[cycle demand] per SKU.

    ``errors`` (n, m): p-day cumulative errors (actual - forecast) from past
    windows. NaN entries are ignored; SKUs without samples get NaN. A negative
    value means the forecast has been systematically too high.
    """
    e = np.asarray(errors, float)
    target = (1 - fill_rate) * np.atleast_1d(np.asarray(cycle_demand, float))
    valid = np.isfinite(e)
    cnt = valid.sum(axis=1)
    e0 = np.where(valid, e, 0.0)

    def shortage(sv):
        return (np.where(valid, np.maximum(e0 - sv[:, None], 0.0), 0.0).sum(axis=1) / np.maximum(cnt, 1)) - target

    emin = np.where(valid, e, np.inf).min(axis=1)
    emax = np.where(valid, e, -np.inf).max(axis=1)
    lo = np.where(cnt > 0, emin - target - 1.0, 0.0)
    hi = np.where(cnt > 0, emax, 0.0)
    ss = _bisect(shortage, lo, hi)
    return np.where(cnt > 0, ss, np.nan)
