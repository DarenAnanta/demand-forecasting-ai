"""Daily SKU-level demand panel and the ``PanelData`` container used by models."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)


def build_daily_panel(clean: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Aggregate clean sales lines into a complete SKU × day panel.

    Missing SKU-days are filled with zero demand (no sales recorded). Days on
    which the shop was closed (Saturdays, holidays) therefore have zero demand.
    Price on zero-sales days is left missing (NaN).
    """
    daily = (
        clean.groupby(["StockCode", "Date"], observed=True)
        .agg(sales=("Quantity", "sum"), revenue=("Revenue", "sum"), n_orders=("InvoiceNo", "nunique"))
        .reset_index()
    )
    start = pd.Timestamp(start) if start else daily["Date"].min()
    end = pd.Timestamp(end) if end else daily["Date"].max()
    dates = pd.date_range(start, end, freq="D")
    skus = np.sort(daily["StockCode"].unique())
    full = pd.MultiIndex.from_product([skus, dates], names=["StockCode", "Date"])
    panel = daily.set_index(["StockCode", "Date"]).reindex(full).reset_index()
    panel["sales"] = panel["sales"].fillna(0).astype(np.float32)
    panel["revenue"] = panel["revenue"].fillna(0).astype(np.float32)
    panel["n_orders"] = panel["n_orders"].fillna(0).astype(np.int16)
    panel["price"] = (panel["revenue"] / panel["sales"].replace(0, np.nan)).astype(np.float32)
    panel["StockCode"] = panel["StockCode"].astype("category")
    return panel


def sku_descriptions(clean: pd.DataFrame) -> pd.Series:
    """Most frequent description per StockCode."""
    return (
        clean.dropna(subset=["Description"])
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.value_counts().index[0].strip())
    )


def select_skus(
    panel: pd.DataFrame, cutoff: pd.Timestamp, first_sale_before: str, min_active_days: int, min_last_sale_after: str
) -> list[str]:
    """Select SKUs using only data strictly before ``cutoff`` (no look-ahead bias)."""
    hist = panel[(panel["Date"] <= cutoff) & (panel["sales"] > 0)]
    g = hist.groupby("StockCode", observed=True)["Date"]
    stats = pd.DataFrame({"first": g.min(), "last": g.max(), "active": g.size()})
    keep = stats[
        (stats["first"] < pd.Timestamp(first_sale_before))
        & (stats["active"] >= min_active_days)
        & (stats["last"] >= pd.Timestamp(min_last_sale_after))
    ]
    log.info("Selected %d of %d SKUs", len(keep), panel["StockCode"].nunique())
    return sorted(keep.index.astype(str))


def classify_demand(y: np.ndarray) -> tuple[str, float, float]:
    """Syntetos–Boylan–Croston (2005) demand classification.

    ADI = average inter-demand interval (days between non-zero demands),
    CV² = squared coefficient of variation of non-zero demand sizes.
    Cut-offs: ADI 1.32 and CV² 0.49. Zeros on closed days (Saturdays) are
    excluded by the caller if desired.
    """
    nz = y[y > 0]
    if len(nz) < 2:
        return "lumpy", float("inf"), float("nan")
    adi = len(y) / len(nz)
    cv2 = float((nz.std() / nz.mean()) ** 2)
    if adi < 1.32:
        cls = "smooth" if cv2 < 0.49 else "erratic"
    else:
        cls = "intermittent" if cv2 < 0.49 else "lumpy"
    return cls, float(adi), cv2


@dataclass
class PanelData:
    """Wide-format demand data for a set of SKUs.

    ``Y`` and ``P`` have shape (n_skus, n_days). ``P`` is NaN when nothing sold.
    Models receive a panel truncated at the forecast origin, so they cannot see
    future observations by construction.
    """

    sku_ids: np.ndarray
    dates: pd.DatetimeIndex
    Y: np.ndarray
    P: np.ndarray
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_skus(self) -> int:
        return self.Y.shape[0]

    @property
    def n_days(self) -> int:
        return self.Y.shape[1]

    @classmethod
    def from_long(cls, panel: pd.DataFrame, meta: pd.DataFrame | None = None) -> "PanelData":
        """Pivot the long panel (StockCode, Date, sales, price) to wide arrays."""
        y = panel.pivot(index="StockCode", columns="Date", values="sales").sort_index()
        p = panel.pivot(index="StockCode", columns="Date", values="price").reindex(y.index)
        sku = y.index.astype(str).to_numpy()
        m = meta.reindex(sku) if meta is not None else pd.DataFrame(index=sku)
        return cls(sku, pd.DatetimeIndex(y.columns), y.to_numpy(np.float32), p.to_numpy(np.float32), m)

    def truncate(self, origin: int) -> "PanelData":
        """Return data up to and including day index ``origin``."""
        if not 0 <= origin < self.n_days:
            raise IndexError(f"origin {origin} outside [0, {self.n_days})")
        return PanelData(self.sku_ids, self.dates[: origin + 1], self.Y[:, : origin + 1], self.P[:, : origin + 1], self.meta)

    def select(self, skus: list[str] | np.ndarray) -> "PanelData":
        """Return a panel restricted to the given SKUs (order preserved)."""
        pos = {s: i for i, s in enumerate(self.sku_ids)}
        missing = [s for s in skus if s not in pos]
        if missing:
            raise KeyError(f"Unknown SKUs: {missing[:5]}")
        idx = np.array([pos[s] for s in skus], dtype=int)
        return PanelData(self.sku_ids[idx], self.dates, self.Y[idx], self.P[idx], self.meta.iloc[idx] if len(self.meta) else self.meta)

    def future_dates(self, horizon: int) -> pd.DatetimeIndex:
        """The ``horizon`` calendar days after the last observed day."""
        return pd.date_range(self.dates[-1] + pd.DateOffset(days=1), periods=horizon, freq="D")
