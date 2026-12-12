import numpy as np
import pandas as pd
import pytest

from src.data.calendar import calendar_features
from src.data.clean import clean_transactions
from src.data.panel import build_daily_panel, classify_demand, select_skus
from src.forecasting.origins import backtest_origins

REGEX = r"^\d{5}[A-Za-z]{0,2}$"


def test_cleaning_rules(raw_transactions):
    clean, rep = clean_transactions(raw_transactions, REGEX, "2010-12-08")
    assert rep.duplicates == 1
    assert rep.non_product_codes == 2            # POST and B
    assert rep.after_end_date == 1
    assert rep.matched_cancelled_sales == 1      # 500 gliders order cancelled
    assert set(clean["StockCode"]) == {"85123A", "22633", "21730"}
    assert (clean["Quantity"] > 0).all() and (clean["UnitPrice"] > 0).all()
    assert not clean["InvoiceNo"].str.startswith("C").any()
    assert np.isclose(clean["Revenue"], clean["Quantity"] * clean["UnitPrice"]).all()
    assert rep.clean_rows == len(clean) == 3


def test_partial_return_does_not_remove_sale(raw_transactions):
    clean, _ = clean_transactions(raw_transactions, REGEX, "2010-12-08")
    assert clean.loc[clean.StockCode == "22633", "Quantity"].sum() == 6


def test_daily_panel_is_complete_and_zero_filled(raw_transactions):
    clean, _ = clean_transactions(raw_transactions, REGEX, "2010-12-08")
    p = build_daily_panel(clean, "2010-12-01", "2010-12-08")
    assert len(p) == 3 * 8
    assert p["sales"].sum() == clean["Quantity"].sum()
    assert p.loc[p.sales == 0, "price"].isna().all()


def test_select_skus_ignores_data_after_cutoff():
    dates = pd.date_range("2011-01-01", periods=100)
    a = pd.DataFrame({"StockCode": "A", "Date": dates, "sales": 1.0})
    b = pd.DataFrame({"StockCode": "B", "Date": dates, "sales": np.r_[np.zeros(80), np.ones(20)]})  # sells only after cutoff
    panel = pd.concat([a, b])
    cutoff = dates[79]
    assert select_skus(panel, cutoff, "2011-02-01", 30, "2011-03-01") == ["A"]


def test_classify_demand():
    assert classify_demand(np.ones(100) * 5)[0] == "smooth"
    assert classify_demand(np.tile([0, 0, 0, 5], 25))[0] == "intermittent"
    assert classify_demand(np.tile([0, 0, 1, 0, 50], 20))[0] == "lumpy"
    assert classify_demand(np.tile([1, 40, 2, 30], 25))[0] == "erratic"


def test_panel_truncate_and_select(panel):
    t = panel.truncate(99)
    assert t.n_days == 100 and t.dates[-1] == panel.dates[99]
    s = panel.select(["SKU003", "SKU001"])
    assert list(s.sku_ids) == ["SKU003", "SKU001"]
    np.testing.assert_array_equal(s.Y[0], panel.Y[3])
    with pytest.raises(KeyError):
        panel.select(["NOPE"])
    with pytest.raises(IndexError):
        panel.truncate(10_000)
    assert panel.future_dates(3)[0] == panel.dates[-1] + pd.DateOffset(days=1)


def test_backtest_origins():
    assert backtest_origins(373, 28, 3, 28) == [288, 316, 344]
    with pytest.raises(ValueError):
        backtest_origins(50, 28, 3, 28)


def test_calendar_features():
    c = calendar_features(pd.to_datetime(["2011-12-24", "2011-12-26", "2011-12-31"]))
    assert list(c["days_to_xmas"]) == [1, 364, 359]
    assert list(c["is_holiday"]) == [0, 1, 0]
    assert c["is_saturday"].tolist() == [1, 0, 1]
