"""Cleaning of raw transactions into net merchandise sales lines.

Rules (documented in DATA_PIPELINE.md):

1. Drop exact duplicate rows.
2. Keep only merchandise stock codes (``^\\d{5}[A-Za-z]{0,2}$``); postage, fees,
   manual adjustments, gift vouchers etc. are removed.
3. Drop the partial last day (after ``end_date``).
4. Split cancellations (invoice prefix ``C``) from sales. Bad-debt adjustment
   invoices (prefix ``A``) and non-positive quantity / price lines are removed
   (stock adjustments such as "damaged" carry quantity < 0 and price 0).
5. Cancellation matching: a sale line whose (CustomerID, StockCode, Quantity)
   exactly matches a later cancellation line is removed, because the order did
   not consume stock. Each cancellation cancels at most one sale line.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class CleaningReport:
    """Row counts removed at each cleaning step."""

    raw_rows: int = 0
    duplicates: int = 0
    non_product_codes: int = 0
    after_end_date: int = 0
    cancellation_lines: int = 0
    other_invalid: int = 0
    matched_cancelled_sales: int = 0
    clean_rows: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def match_cancellations(sales: pd.DataFrame, cancels: pd.DataFrame) -> pd.Index:
    """Return the index of sale lines cancelled by an exactly matching cancellation.

    A sale matches a cancellation when CustomerID and StockCode are equal, the
    cancelled quantity equals the sold quantity and the sale happened no later
    than the cancellation. The most recent eligible sale is matched, and every
    sale/cancellation is used at most once.
    """
    c = cancels.dropna(subset=["CustomerID"]).copy()
    c["Quantity"] = -c["Quantity"]
    keys = ["CustomerID", "StockCode", "Quantity"]
    s = sales.dropna(subset=["CustomerID"])
    # Only sale lines whose key appears in a cancellation can be matched.
    s = s[pd.MultiIndex.from_frame(s[keys]).isin(pd.MultiIndex.from_frame(c[keys]))]
    s_groups = {k: g.sort_values("InvoiceDate") for k, g in s.groupby(keys, sort=False)}

    removed: list = []
    used: set = set()
    for key, cg in c.sort_values("InvoiceDate").groupby(keys, sort=False):
        sg = s_groups.get(key)
        if sg is None:
            continue
        for cdate in cg["InvoiceDate"]:
            eligible = sg[(sg["InvoiceDate"] <= cdate) & (~sg.index.isin(used))]
            if len(eligible):
                idx = eligible.index[-1]
                used.add(idx)
                removed.append(idx)
    return pd.Index(removed)


def clean_transactions(
    raw: pd.DataFrame, product_code_regex: str, end_date: str
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the cleaning rules and return (clean sales lines, report)."""
    rep = CleaningReport(raw_rows=len(raw))
    df = raw.copy()

    n = len(df)
    df = df.drop_duplicates()
    rep.duplicates = n - len(df)

    n = len(df)
    df = df[df["StockCode"].astype(str).str.match(product_code_regex)]
    rep.non_product_codes = n - len(df)
    df["StockCode"] = df["StockCode"].str.upper()

    n = len(df)
    df = df[df["InvoiceDate"] < pd.Timestamp(end_date) + pd.DateOffset(days=1)]
    rep.after_end_date = n - len(df)

    is_cancel = df["InvoiceNo"].str.startswith("C")
    cancels = df[is_cancel]
    rep.cancellation_lines = int(is_cancel.sum())
    df = df[~is_cancel]

    n = len(df)
    valid = df["InvoiceNo"].str.fullmatch(r"\d+") & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)
    df = df[valid]
    rep.other_invalid = n - len(df)

    cancelled_idx = match_cancellations(df, cancels)
    rep.matched_cancelled_sales = len(cancelled_idx)
    df = df.drop(index=cancelled_idx)

    df = df.assign(Revenue=df["Quantity"] * df["UnitPrice"], Date=df["InvoiceDate"].dt.normalize())
    rep.clean_rows = len(df)
    log.info("Cleaning report: %s", rep.to_dict())
    return df.reset_index(drop=True), rep
