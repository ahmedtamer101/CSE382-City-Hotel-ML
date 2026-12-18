"""Deterministic, row-wise feature engineering (no statistics learned -> no leakage).

Each derived feature inherits the availability of its source fields.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTH_TO_NUM = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}

ENGINEERED_FEATURES = {
    "ArrivalMonthNum": "Arrival month as 1-12",
    "ArrivalMonthSin": "Cyclical month encoding (December is next to January)",
    "ArrivalMonthCos": "Cyclical month encoding (December is next to January)",
    "ArrivalDayOfWeek": "Weekday of arrival, derived from year/month/day",
    "TotalNights": "StaysInWeekendNights + StaysInWeekNights",
    "WeekendNightRatio": "Share of booked nights that are weekend nights",
    "TotalGuests": "Adults + Children + Babies",
    "HasKids": "1 if Children + Babies > 0",
    "HasAgent": "1 if booked through a travel agent",
    "HasCompany": "1 if a company is attached (Company itself is 95 % missing)",
}


def add_features(df: pd.DataFrame, *, preserve_unknown: bool = False) -> pd.DataFrame:
    out = df.copy()

    month = out["ArrivalDateMonth"].map(MONTH_TO_NUM)
    out["ArrivalMonthNum"] = month
    out["ArrivalMonthSin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["ArrivalMonthCos"] = np.cos(2 * np.pi * (month - 1) / 12)

    dates = pd.to_datetime(
        pd.DataFrame({"year": out["ArrivalDateYear"], "month": month,
                      "day": out["ArrivalDateDayOfMonth"]}),
        errors="coerce")
    out["ArrivalDayOfWeek"] = dates.dt.day_name()

    weekend = out["StaysInWeekendNights"]
    week = out["StaysInWeekNights"]
    if not preserve_unknown:
        weekend, week = weekend.fillna(0), week.fillna(0)
    total = weekend + week
    out["TotalNights"] = total
    out["WeekendNightRatio"] = np.where(total > 0, weekend / total.where(total > 0, 1), 0.0)

    party = out[["Adults", "Children", "Babies"]]
    if not preserve_unknown:
        party = party.fillna(0)
    kids = party["Children"] + party["Babies"]
    out["TotalGuests"] = party["Adults"] + kids
    out["HasKids"] = (kids > 0).astype(float).where(kids.notna() | party["Children"].gt(0)
                                                   | party["Babies"].gt(0))
    out.loc[party["Children"].gt(0) | party["Babies"].gt(0), "HasKids"] = 1
    if preserve_unknown:
        out["WeekendNightRatio"] = out["WeekendNightRatio"].where(total.notna())

    agent = out["Agent"].astype("object")
    out["HasAgent"] = (agent.notna() & (agent != "None")).astype(int)
    out["HasCompany"] = out["Company"].notna().astype(int)
    return out
