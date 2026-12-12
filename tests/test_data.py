import numpy as np
import pandas as pd
import pytest

from src.data.calendar import OperatingCalendar, calendar_features
from src.data.clean import clean_transactions
from src.data.panel import PanelData, asof_long, build_daily_panel, classify_demand, select_skus
from src.data.validate import DataValidationError, validate_clean, validate_panel
from src.forecasting.origins import backtest_origins, split_origins
from tests.conftest import make_panel

REGEX = r"^\d{5}[A-Za-z]{0,2}$"


def test_cleaning_rules(raw_transactions):
    clean, rep, cancelled = clean_transactions(raw_transactions, REGEX, "2010-12-08")
    assert rep.duplicates == 1
    assert rep.non_product_codes == 2            # POST and B
    assert rep.after_end_date == 1
    assert rep.matched_cancelled_sales == 1      # 500 gliders order cancelled
    assert set(clean["StockCode"]) == {"85123A", "22633", "21730"}
    assert rep.clean_rows == len(clean) == 3
    validate_clean(clean, "2010-12-08")
    # the removed sale is reported with its own cancellation date
    assert len(cancelled) == 1
    row = cancelled.iloc[0]
    assert row["StockCode"] == "84077" and row["Quantity"] == 500
    assert row["Date"] == pd.Timestamp("2010-12-02") and row["CancelDate"] == pd.Timestamp("2010-12-02")


def test_partial_return_does_not_remove_sale(raw_transactions):
    clean, _, _ = clean_transactions(raw_transactions, REGEX, "2010-12-08")
    assert clean.loc[clean.StockCode == "22633", "Quantity"].sum() == 6


def test_daily_panel_is_complete_and_zero_filled(raw_transactions):
    clean, _, _ = clean_transactions(raw_transactions, REGEX, "2010-12-08")
    p = build_daily_panel(clean, "2010-12-01", "2010-12-08")
    assert len(p) == 3 * 8
    assert p["sales"].sum() == clean["Quantity"].sum()
    assert p.loc[p.sales == 0, "price"].isna().all()
    validate_panel(p)


def _toy_panel_with_late_cancellation() -> PanelData:
    dates = pd.date_range("2011-01-03", periods=20)
    Y = np.ones((2, 20), np.float32)
    P = np.full((2, 20), 2.0, np.float32)
    Y[0, 5] = 0.0
    P[0, 5] = np.nan  # final view: the day-5 order of SKU A was cancelled on day 10
    adj = pd.DataFrame({"sku": ["A"], "sale_day": [5], "cancel_day": [10], "units": [3.0], "revenue": [12.0]})
    return PanelData(np.array(["A", "B"]), dates, Y, P, pd.DataFrame(index=["A", "B"]), adj=adj)


def test_truncate_is_point_in_time():
    p = _toy_panel_with_late_cancellation()
    before = p.truncate(7)           # cancellation not yet known -> the sale is visible
    assert before.Y[0, 5] == 3.0 and before.P[0, 5] == pytest.approx(4.0)
    after = p.truncate(12)           # cancellation known -> sale removed
    assert after.Y[0, 5] == 0.0 and np.isnan(after.P[0, 5])
    np.testing.assert_array_equal(before.Y[1], p.Y[1, :8])
    # nested truncation stays point-in-time and the original panel is not modified
    assert after.truncate(7).Y[0, 5] == 3.0
    assert p.Y[0, 5] == 0.0
    # selection keeps the shop-level total and the relevant adjustments
    s = p.select(["A"])
    np.testing.assert_array_equal(s.shop_total, p.shop_total)
    assert s.truncate(7).Y[0, 5] == 3.0 and len(p.select(["B"]).adj) == 0


def test_asof_long_adds_back_late_cancellations():
    dates = pd.date_range("2011-01-01", periods=10)
    long = pd.DataFrame({"StockCode": "A", "Date": dates, "sales": 1.0, "revenue": 2.0, "price": 2.0})
    ev = pd.DataFrame({"StockCode": ["A"], "Date": [dates[2]], "CancelDate": [dates[6]], "units": [4.0], "revenue": [8.0]})
    assert asof_long(long, ev, dates[4]).set_index("Date").loc[dates[2], "sales"] == 5.0
    assert asof_long(long, ev, dates[8]).set_index("Date").loc[dates[2], "sales"] == 1.0
    assert asof_long(long, ev, dates[4])["Date"].max() == dates[4]


def test_select_skus_ignores_data_after_cutoff():
    dates = pd.date_range("2011-01-01", periods=100)
    a = pd.DataFrame({"StockCode": "A", "Date": dates, "sales": 1.0})
    b = pd.DataFrame({"StockCode": "B", "Date": dates, "sales": np.r_[np.zeros(80), np.ones(20)]})  # sells only after cutoff
    c = pd.DataFrame({"StockCode": "C", "Date": dates, "sales": np.r_[np.ones(40), np.zeros(60)]})  # stopped selling
    panel = pd.concat([a, b, c])
    cutoff = dates[79]
    assert select_skus(panel, cutoff, min_age_days=30, min_active_days=30, max_days_since_last_sale=14) == ["A"]


def test_operating_calendar_learns_closures():
    dates = pd.date_range("2010-12-01", "2011-02-28")
    total = np.where(dates.dayofweek == 5, 0.0, 10.0)
    shutdown = (dates >= "2010-12-24") & (dates <= "2011-01-02")
    total[shutdown | dates.isin(pd.to_datetime(["2010-12-27", "2010-12-28", "2011-01-03"]))] = 0.0
    cal = OperatingCalendar.learn(dates, total)
    assert cal.closed_weekdays == frozenset({5}) and cal.closes_on_bank_holidays
    nxt = pd.date_range("2011-12-20", "2012-01-05")
    closed = set(nxt[cal.is_closed(nxt)].strftime("%m-%d"))
    assert {"12-24", "12-28", "12-31", "01-02"} <= closed      # learned year-end shutdown
    assert "12-22" not in closed and "01-04" not in closed
    assert cal.is_closed(pd.to_datetime(["2011-04-22"]))[0]    # Good Friday (bank holiday)
    # not enough history -> no weekday rule
    assert OperatingCalendar.learn(dates[:20], total[:20]).closed_weekdays == frozenset()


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


def test_backtest_origins_and_split():
    assert backtest_origins(373, 28, 3, 28) == [288, 316, 344]
    with pytest.raises(ValueError):
        backtest_origins(50, 28, 3, 28)
    sp = split_origins(373, {"horizon": 28, "origin_step": 28, "n_validation_origins": 2, "n_test_origins": 3})
    assert sp == {"validation": [232, 260], "test": [288, 316, 344]}


def test_calendar_features():
    c = calendar_features(pd.to_datetime(["2011-12-24", "2011-12-26", "2011-12-31"]))
    assert list(c["days_to_xmas"]) == [1, 364, 359]
    assert list(c["is_holiday"]) == [0, 1, 0]
    assert c["is_closed"].tolist() == [1, 1, 1]          # fallback rule: Saturday or bank holiday
    c2 = calendar_features(pd.to_datetime(["2011-12-24", "2011-12-26"]), closed=np.array([False, True]))
    assert c2["is_closed"].tolist() == [0, 1]


def test_validate_panel_rejects_bad_tables():
    p = build_daily_panel(pd.DataFrame({"StockCode": ["A", "B"], "Date": pd.to_datetime(["2011-01-01", "2011-01-03"]),
                                        "Quantity": [1, 2], "Revenue": [2.0, 4.0], "InvoiceNo": ["1", "2"]}))
    validate_panel(p)
    with pytest.raises(DataValidationError):
        validate_panel(p.drop(index=p.index[0]))                      # incomplete grid
    with pytest.raises(DataValidationError):
        validate_panel(p.assign(sales=-p["sales"]))                   # negative sales
    bad = p.copy()
    bad.loc[bad["sales"] > 0, "price"] = np.nan
    with pytest.raises(DataValidationError):
        validate_panel(bad)                                           # price missing on a selling day


def test_make_panel_fixture_has_closed_saturdays():
    p = make_panel()
    assert p.operating_calendar().closed_weekdays == frozenset({5})
