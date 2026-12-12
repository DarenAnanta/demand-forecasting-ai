"""Shared synthetic fixtures — tests never require the real dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.panel import PanelData  # noqa: E402


def make_panel(n_skus: int = 12, n_days: int = 200, seed: int = 0) -> PanelData:
    """Poisson demand with a weekly pattern, Saturdays closed."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2011-01-03", periods=n_days, freq="D")
    weekly = np.array([1.0, 1.1, 1.0, 1.3, 0.8, 0.0, 0.5])[dates.dayofweek]
    level = rng.uniform(1, 20, size=(n_skus, 1))
    Y = rng.poisson(level * weekly).astype(np.float32)
    P = np.where(Y > 0, rng.uniform(1, 5, size=(n_skus, 1)), np.nan).astype(np.float32)
    meta = pd.DataFrame({"description": [f"ITEM {i}" for i in range(n_skus)],
                         "demand_class": np.where(np.arange(n_skus) % 2, "lumpy", "erratic"),
                         "volume_tier": "medium", "mean_daily_sales": Y.mean(1), "zero_share": (Y == 0).mean(1),
                         "median_price": np.nanmedian(P, 1)}, index=[f"SKU{i:03d}" for i in range(n_skus)])
    return PanelData(meta.index.to_numpy(), dates, Y, P, meta)


@pytest.fixture
def panel() -> PanelData:
    return make_panel()


@pytest.fixture
def raw_transactions() -> pd.DataFrame:
    rows = [
        # InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
        ("536365", "85123A", "HEART", 6, "2010-12-01 08:26", 2.55, 17850.0, "United Kingdom"),
        ("536365", "85123A", "HEART", 6, "2010-12-01 08:26", 2.55, 17850.0, "United Kingdom"),   # duplicate
        ("536366", "22633", "HAND WARMER", 6, "2010-12-01 08:28", 1.85, 17850.0, "United Kingdom"),
        ("536367", "POST", "POSTAGE", 1, "2010-12-01 09:00", 18.0, 12583.0, "France"),           # non-product
        ("536368", "84077", "GLIDERS", 500, "2010-12-02 10:00", 0.21, 13000.0, "United Kingdom"),
        ("C536369", "84077", "GLIDERS", -500, "2010-12-02 11:00", 0.21, 13000.0, "United Kingdom"),  # cancels the line above
        ("C536370", "22633", "HAND WARMER", -2, "2010-12-02 12:00", 1.85, 17850.0, "United Kingdom"),  # partial return, no match
        ("536371", "22633", "damaged", -3, "2010-12-03 12:00", 0.0, np.nan, "United Kingdom"),     # stock adjustment
        ("A563185", "B", "Adjust bad debt", 1, "2010-12-03 14:00", 11062.06, np.nan, "United Kingdom"),
        ("536372", "21730", "LANTERN", 4, "2010-12-03 15:00", 4.25, np.nan, "United Kingdom"),
        ("536373", "21730", "LANTERN", 2, "2010-12-09 12:00", 4.25, 15000.0, "United Kingdom"),   # after end date
    ]
    df = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df
