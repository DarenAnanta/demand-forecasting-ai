"""Daily SKU-level demand panel and the ``PanelData`` container used by models."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.calendar import OperatingCalendar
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


def asof_long(panel: pd.DataFrame, cancelled_daily: pd.DataFrame | None, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Long panel restricted to ``Date <= cutoff`` as it was known at ``cutoff``.

    Sales lines whose cancellation happened after ``cutoff`` were still visible
    at that time, so they are added back (ISSUE-015).
    """
    hist = panel[panel["Date"] <= cutoff].copy()
    if cancelled_daily is None or cancelled_daily.empty:
        return hist
    ev = cancelled_daily[(cancelled_daily["Date"] <= cutoff) & (cancelled_daily["CancelDate"] > cutoff)]
    if ev.empty:
        return hist
    add = ev.groupby(["StockCode", "Date"], observed=True)[["units", "revenue"]].sum()
    key = pd.MultiIndex.from_arrays([hist["StockCode"].astype(str), hist["Date"]])
    add.index = pd.MultiIndex.from_arrays([add.index.get_level_values(0).astype(str), add.index.get_level_values(1)])
    a = add.reindex(key).fillna(0.0).to_numpy()
    hist["sales"] = hist["sales"].to_numpy() + a[:, 0]
    hist["revenue"] = hist["revenue"].to_numpy() + a[:, 1]
    hist["price"] = (hist["revenue"] / hist["sales"].replace(0, np.nan)).astype(np.float32)
    return hist


def select_skus(
    panel: pd.DataFrame, cutoff: pd.Timestamp, min_age_days: int, min_active_days: int, max_days_since_last_sale: int
) -> list[str]:
    """Select SKUs using only data up to ``cutoff`` (no look-ahead bias).

    A SKU qualifies if its first sale was at least ``min_age_days`` before the
    cutoff, it sold on at least ``min_active_days`` days, and its last sale was
    at most ``max_days_since_last_sale`` days before the cutoff.
    """
    hist = panel[(panel["Date"] <= cutoff) & (panel["sales"] > 0)]
    g = hist.groupby("StockCode", observed=True)["Date"]
    stats = pd.DataFrame({"first": g.min(), "last": g.max(), "active": g.size()})
    keep = stats[
        (stats["first"] <= cutoff - pd.DateOffset(days=min_age_days))
        & (stats["active"] >= min_active_days)
        & (stats["last"] >= cutoff - pd.DateOffset(days=max_days_since_last_sale))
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

    ``Y`` and ``P`` have shape (n_skus, n_days); ``P`` is NaN when nothing sold.
    ``Y`` is net demand *as known at the end of the data*. ``adj`` lists sales
    that were removed because of a later cancellation (columns ``sku``,
    ``sale_day``, ``cancel_day``, ``units``, ``revenue``; day indices relative to
    ``dates[0]``). ``truncate(o)`` returns the history as it was known at day
    ``o``: data after ``o`` is cut off and sales cancelled only after ``o`` are
    added back. Models only ever receive such truncated panels.

    ``shop_total`` is the daily demand of the whole modelling panel; it is kept
    when selecting SKUs so that opening days are always learned shop-wide.
    """

    sku_ids: np.ndarray
    dates: pd.DatetimeIndex
    Y: np.ndarray
    P: np.ndarray
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    shop_total: np.ndarray | None = None
    adj: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if self.shop_total is None:
            self.shop_total = np.asarray(self.Y, np.float64).sum(axis=0)
        if self.adj is None:
            self.adj = pd.DataFrame({"sku": pd.Series(dtype=str), "sale_day": pd.Series(dtype=int),
                                     "cancel_day": pd.Series(dtype=int), "units": pd.Series(dtype=float),
                                     "revenue": pd.Series(dtype=float)})

    @property
    def n_skus(self) -> int:
        return self.Y.shape[0]

    @property
    def n_days(self) -> int:
        return self.Y.shape[1]

    @classmethod
    def from_long(cls, panel: pd.DataFrame, meta: pd.DataFrame | None = None,
                  cancelled_daily: pd.DataFrame | None = None) -> "PanelData":
        """Pivot the long panel (StockCode, Date, sales, price) to wide arrays."""
        y = panel.pivot(index="StockCode", columns="Date", values="sales").sort_index()
        p = panel.pivot(index="StockCode", columns="Date", values="price").reindex(y.index)
        sku = y.index.astype(str).to_numpy()
        dates = pd.DatetimeIndex(y.columns)
        m = meta.reindex(sku) if meta is not None else pd.DataFrame(index=sku)
        adj = None
        if cancelled_daily is not None and len(cancelled_daily):
            ev = cancelled_daily[cancelled_daily["StockCode"].astype(str).isin(set(sku))]
            adj = pd.DataFrame({
                "sku": ev["StockCode"].astype(str).to_numpy(),
                "sale_day": (pd.DatetimeIndex(ev["Date"]) - dates[0]).days.to_numpy(),
                "cancel_day": (pd.DatetimeIndex(ev["CancelDate"]) - dates[0]).days.to_numpy(),
                "units": ev["units"].to_numpy(float), "revenue": ev["revenue"].to_numpy(float),
            })
        Y = y.to_numpy(np.float32)
        return cls(sku, dates, Y, p.to_numpy(np.float32), m, Y.astype(np.float64).sum(axis=0), adj)

    def truncate(self, origin: int) -> "PanelData":
        """History up to and including day ``origin``, as known at that day."""
        if not 0 <= origin < self.n_days:
            raise IndexError(f"origin {origin} outside [0, {self.n_days})")
        Y = self.Y[:, : origin + 1].copy()
        P = self.P[:, : origin + 1].copy()
        a = self.adj
        late = a[(a["sale_day"] <= origin) & (a["cancel_day"] > origin)]
        if len(late):
            pos = {s: i for i, s in enumerate(self.sku_ids)}
            rows = late["sku"].map(pos).to_numpy(int)
            cols = late["sale_day"].to_numpy(int)
            rev = np.nan_to_num(P) * Y
            np.add.at(Y, (rows, cols), late["units"].to_numpy(np.float32))
            np.add.at(rev, (rows, cols), late["revenue"].to_numpy(np.float32))
            with np.errstate(divide="ignore", invalid="ignore"):
                P = np.where(Y > 0, rev / np.where(Y > 0, Y, 1.0), np.nan).astype(np.float32)
        known = a[(a["sale_day"] <= origin) & (a["cancel_day"] <= origin)].reset_index(drop=True)
        return PanelData(self.sku_ids, self.dates[: origin + 1], Y, P, self.meta,
                         self.shop_total[: origin + 1], known)

    def select(self, skus: list[str] | np.ndarray) -> "PanelData":
        """Return a panel restricted to the given SKUs (order preserved)."""
        pos = {s: i for i, s in enumerate(self.sku_ids)}
        missing = [s for s in skus if s not in pos]
        if missing:
            raise KeyError(f"Unknown SKUs: {missing[:5]}")
        idx = np.array([pos[s] for s in skus], dtype=int)
        keep = set(self.sku_ids[idx])
        return PanelData(self.sku_ids[idx], self.dates, self.Y[idx], self.P[idx],
                         self.meta.iloc[idx] if len(self.meta) else self.meta,
                         self.shop_total, self.adj[self.adj["sku"].isin(keep)].reset_index(drop=True))

    def future_dates(self, horizon: int) -> pd.DatetimeIndex:
        """The ``horizon`` calendar days after the last observed day."""
        return pd.date_range(self.dates[-1] + pd.DateOffset(days=1), periods=horizon, freq="D")

    def operating_calendar(self) -> OperatingCalendar:
        """Opening-day rules learned from this panel's (shop-level) history."""
        return OperatingCalendar.learn(self.dates, self.shop_total)
