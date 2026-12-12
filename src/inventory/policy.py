"""Classical inventory formulas (Silver, Pyke & Thomas, 2017).

All quantities are in units per day unless stated otherwise. Normal
approximation of demand over the protection interval is used, which is a
simplification for lumpy demand and is stated as a limitation.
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
    service_level: float = 0.95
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
