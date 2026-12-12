"""Calendar features that are known in advance (no leakage).

UK (England & Wales) bank holidays for the data period, source:
https://www.gov.uk/bank-holidays (historical list).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UK_BANK_HOLIDAYS = pd.to_datetime([
    "2010-12-27", "2010-12-28",
    "2011-01-03", "2011-04-22", "2011-04-25", "2011-04-29",
    "2011-05-02", "2011-05-30", "2011-08-29", "2011-12-26", "2011-12-27",
])


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return deterministic calendar features for the given dates."""
    dates = pd.DatetimeIndex(dates)
    xmas = pd.to_datetime([f"{y}-12-25" for y in dates.year])
    days_to_xmas = (xmas - dates).days
    days_to_xmas = np.where(days_to_xmas < 0, days_to_xmas + 365, days_to_xmas)
    return pd.DataFrame(
        {
            "dow": dates.dayofweek.astype(np.int8),
            "dom": dates.day.astype(np.int8),
            "month": dates.month.astype(np.int8),
            "weekofyear": dates.isocalendar().week.to_numpy().astype(np.int8),
            "is_holiday": dates.isin(UK_BANK_HOLIDAYS).astype(np.int8),
            "is_saturday": (dates.dayofweek == 5).astype(np.int8),
            "days_to_xmas": days_to_xmas.astype(np.int16),
        },
        index=dates,
    )
