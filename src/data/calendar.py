"""Calendar information that is known in advance (no leakage).

Two pieces live here:

* ``calendar_features`` — deterministic features of a date (weekday, month,
  bank holiday, days to Christmas, ...).
* ``OperatingCalendar`` — when is the shop open? The data contain no explicit
  opening hours, so the calendar is *learned from the sales history available
  at the forecast origin* and applied identically to every model (DECISION
  D-021). A day is considered closed when

  1. its weekday had no sales on any past occurrence (with at least
     ``min_weeks`` occurrences) — in this dataset: Saturdays;
  2. it is an England & Wales bank holiday and the shop has been closed on
     every bank holiday seen so far;
  3. it falls inside the year-end shutdown observed in the previous year
     (the contiguous range of otherwise unexplained closed days between
     15 December and 10 January).

UK bank holidays: https://www.gov.uk/bank-holidays (published in advance).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

UK_BANK_HOLIDAYS = pd.to_datetime([
    # 2010 (Christmas Day and Boxing Day fell on a weekend -> substitute days)
    "2010-12-27", "2010-12-28",
    # 2011 (29 April: Royal Wedding)
    "2011-01-03", "2011-04-22", "2011-04-25", "2011-04-29",
    "2011-05-02", "2011-05-30", "2011-08-29", "2011-12-26", "2011-12-27",
    # 2012 (needed for forecasts beyond the end of the data)
    "2012-01-02", "2012-04-06", "2012-04-09", "2012-05-07", "2012-06-04",
    "2012-06-05", "2012-08-27", "2012-12-25", "2012-12-26",
])

_YEAR_END = ((12, 15), (1, 10))  # window in which a year-end shutdown is searched


def _in_year_end(dates: pd.DatetimeIndex) -> np.ndarray:
    (m1, d1), (m2, d2) = _YEAR_END
    return np.asarray(((dates.month == m1) & (dates.day >= d1)) | ((dates.month == m2) & (dates.day <= d2)))


def _season_day(dates: pd.DatetimeIndex) -> np.ndarray:
    """Days since 15 December of the 'season' the date belongs to (year-end only)."""
    start_year = np.where(dates.month == 12, dates.year, dates.year - 1)
    starts = pd.to_datetime([f"{y}-12-15" for y in start_year])
    return np.asarray((dates - starts).days)


@dataclass(frozen=True)
class OperatingCalendar:
    """Opening-day rules learned from history; see the module docstring."""

    closed_weekdays: frozenset[int] = frozenset()
    closes_on_bank_holidays: bool = False
    shutdown_days: tuple[int, int] | None = None  # (first, last) days since 15 Dec, inclusive

    @classmethod
    def learn(cls, dates: pd.DatetimeIndex, daily_total: np.ndarray, min_weeks: int = 8) -> "OperatingCalendar":
        """Learn the rules from a history of shop-level daily sales (``> 0`` = open)."""
        dates = pd.DatetimeIndex(dates)
        is_open = np.asarray(daily_total) > 0
        dow = np.asarray(dates.dayofweek)
        closed_wd = frozenset(
            d for d in range(7) if (dow == d).sum() >= min_weeks and not is_open[dow == d].any()
        )
        bh = np.asarray(dates.isin(UK_BANK_HOLIDAYS))
        closes_bh = bool(bh.any() and not is_open[bh].any())

        explained = np.isin(dow, list(closed_wd)) | (bh & closes_bh)
        unexplained = _in_year_end(dates) & ~is_open & ~explained
        shutdown = None
        if unexplained.any():
            sd = _season_day(dates[unexplained])
            shutdown = (int(sd.min()), int(sd.max()))
        return cls(closed_wd, closes_bh, shutdown)

    def is_closed(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """Boolean mask: True where the shop is expected to be closed."""
        dates = pd.DatetimeIndex(dates)
        closed = np.isin(np.asarray(dates.dayofweek), list(self.closed_weekdays))
        if self.closes_on_bank_holidays:
            closed |= np.asarray(dates.isin(UK_BANK_HOLIDAYS))
        if self.shutdown_days is not None:
            sd = _season_day(dates)
            closed |= _in_year_end(dates) & (sd >= self.shutdown_days[0]) & (sd <= self.shutdown_days[1])
        return closed

    def is_open(self, dates: pd.DatetimeIndex) -> np.ndarray:
        return ~self.is_closed(dates)

    def describe(self) -> dict:
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        out = {"closed_weekdays": [names[d] for d in sorted(self.closed_weekdays)],
               "closes_on_bank_holidays": self.closes_on_bank_holidays, "year_end_shutdown": None}
        if self.shutdown_days is not None:
            base = pd.Timestamp("2001-12-15")
            a, b = (base + pd.DateOffset(days=d) for d in self.shutdown_days)
            out["year_end_shutdown"] = f"{a:%d %b} - {b:%d %b}"
        return out


def calendar_features(dates: pd.DatetimeIndex, closed: np.ndarray | None = None) -> pd.DataFrame:
    """Deterministic calendar features for the given dates.

    ``closed`` (from ``OperatingCalendar.is_closed``) adds an ``is_closed``
    column; without it the feature falls back to "Saturday or bank holiday".
    """
    dates = pd.DatetimeIndex(dates)
    xmas = pd.to_datetime([f"{y}-12-25" for y in dates.year])
    days_to_xmas = (xmas - dates).days
    days_to_xmas = np.where(days_to_xmas < 0, days_to_xmas + 365, days_to_xmas)
    is_holiday = dates.isin(UK_BANK_HOLIDAYS)
    if closed is None:
        closed = (dates.dayofweek == 5) | is_holiday
    return pd.DataFrame(
        {
            "dow": dates.dayofweek.astype(np.int8),
            "dom": dates.day.astype(np.int8),
            "month": dates.month.astype(np.int8),
            "weekofyear": dates.isocalendar().week.to_numpy().astype(np.int8),
            "is_holiday": is_holiday.astype(np.int8),
            "is_closed": np.asarray(closed).astype(np.int8),
            "days_to_xmas": days_to_xmas.astype(np.int16),
        },
        index=dates,
    )
