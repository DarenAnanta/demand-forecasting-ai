"""Explicit data-validation checks for every pipeline stage.

Each function raises ``DataValidationError`` with a precise message instead of
letting a malformed table flow silently into modelling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]


class DataValidationError(ValueError):
    """Raised when a table violates an expected invariant."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise DataValidationError(msg)


def validate_raw(raw: pd.DataFrame) -> None:
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    _require(not missing, f"raw data is missing columns {missing}")
    _require(len(raw) > 0, "raw data is empty")
    _require(pd.api.types.is_datetime64_any_dtype(raw["InvoiceDate"]), "InvoiceDate must be datetime")
    for c in ("InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"):
        _require(raw[c].notna().all(), f"raw column {c} contains missing values")


def validate_clean(clean: pd.DataFrame, end_date: str) -> None:
    _require((clean["Quantity"] > 0).all(), "clean data contains non-positive quantities")
    _require((clean["UnitPrice"] > 0).all(), "clean data contains non-positive prices")
    _require(not clean["InvoiceNo"].astype(str).str.startswith(("C", "A")).any(), "clean data contains cancellation/adjustment invoices")
    _require(clean["InvoiceDate"].max() < pd.Timestamp(end_date) + pd.DateOffset(days=1), "clean data extends beyond end_date")
    _require(not clean.duplicated().any(), "clean data contains duplicate lines")
    _require(np.allclose(clean["Revenue"], clean["Quantity"] * clean["UnitPrice"]), "Revenue != Quantity * UnitPrice")


def validate_cancelled(cancelled: pd.DataFrame) -> None:
    _require((cancelled["CancelDate"] >= cancelled["Date"]).all(), "a cancellation precedes the sale it cancels")
    _require((cancelled["Quantity"] > 0).all() if "Quantity" in cancelled else (cancelled["units"] > 0).all(),
             "cancelled sale lines must have positive quantity")


def validate_panel(panel: pd.DataFrame) -> None:
    n_sku, n_day = panel["StockCode"].nunique(), panel["Date"].nunique()
    _require(len(panel) == n_sku * n_day, f"panel is not a complete grid ({len(panel)} != {n_sku}*{n_day})")
    _require(not panel.duplicated(["StockCode", "Date"]).any(), "panel has duplicate SKU-days")
    dates = pd.DatetimeIndex(np.sort(panel["Date"].unique()))
    _require(bool((np.diff(dates.asi8) == 86_400 * 10**9).all()), "panel dates are not contiguous")
    _require((panel["sales"] >= 0).all(), "panel has negative sales")
    _require(panel["sales"].notna().all(), "panel sales contain NaN")
    _require(panel.loc[panel["price"].isna(), "sales"].eq(0).all(), "price is missing on a day with sales")
    _require((panel.loc[panel["sales"] > 0, "price"] > 0).all(), "non-positive price on a day with sales")
