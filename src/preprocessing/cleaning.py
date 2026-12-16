"""Row-level cleaning for the City Hotel (H2) dataset.

Everything here is deterministic and learns nothing from the data, so it is safe
to apply before the train/validation/test split and again at inference time.
"""
from __future__ import annotations

import csv
import re
from datetime import date as calendar_date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.engineering import MONTH_TO_NUM

# Exact source labels from the project specification (Section 4).
EXPECTED_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType",
    "AssignedRoomType", "BookingChanges", "DepositType", "Agent", "Company",
    "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate",
]

NUMERIC_SOURCE_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

# Text values that actually mean "missing" (EDA: Agent 10.25 %, Company 95.35 % are "NULL").
MISSING_MARKERS = {"null", "none", "n/a", "na", "nan", "<na>", ""}
OFFICIAL_H2_SHA256 = "6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4"
OFFICIAL_ROWS = 79_330
ID_COLUMNS = ("Agent", "Company")
DATE_COLUMNS = ("ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth")
INTEGER_ID_TEXT = re.compile(r"\+?[0-9]+(?:\.0+)?")


def load_raw(path: str | Path, *, allow_alternate: bool = False,
             columns: list[str] | None = None, **read_options) -> pd.DataFrame:
    """Validate raw identity and header before reading a full or projected table."""
    from .io import file_sha256

    path = Path(path)
    if not allow_alternate and file_sha256(path) != OFFICIAL_H2_SHA256:
        raise ValueError("H2 SHA-256 mismatch. Use an explicit alternate fixture to bypass identity.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        validate_schema(pd.DataFrame(columns=next(csv.reader(stream), [])))
    df = pd.read_csv(path, usecols=columns, dtype=dict.fromkeys(ID_COLUMNS, "string"), **read_options)
    if not allow_alternate and len(df) != OFFICIAL_ROWS:
        raise ValueError(f"Expected {OFFICIAL_ROWS} rows, got {len(df)}")
    if columns is None:
        standardize(df, require_booking_fields=True)
    return df


def validate_schema(df: pd.DataFrame, expected_rows: int | None = None) -> None:
    if not df.columns.is_unique:
        raise ValueError("Duplicate H2 column labels")
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"H2.csv is missing expected columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        raise ValueError(f"Unexpected columns (did you load H1 or a merged file?): {extra}")
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError("H2 columns must follow source order")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")


def missing_marker(value):
    if isinstance(value, str):
        value = value.strip()
        if value.casefold() in MISSING_MARKERS:
            return np.nan
    return np.nan if pd.isna(value) else value


def standardize(df: pd.DataFrame, *, require_booking_fields: bool = False) -> pd.DataFrame:
    """Fix formatting problems. Used for training AND inference (no rows dropped).

    * strip padded strings (e.g. Meal "BB       ", room types "A               ")
    * turn hidden-missing markers such as "NULL" into real NaN
    * Agent and Company: preserve missing values, normalize integer IDs losslessly
    * Meal: "Undefined" and "SC" both mean no meal package (dataset paper) -> "SC"
    * MarketSegment / DistributionChannel "Undefined" -> NaN (imputed later)
    * cast numeric columns to numbers
    """
    if not df.columns.is_unique:
        raise ValueError("Duplicate booking column labels")
    out = df.copy()
    for col in out:
        if col in ID_COLUMNS:
            out[col] = normalize_identifier(out[col])
        elif col in NUMERIC_SOURCE_COLUMNS:
            field = out[col].map(missing_marker)
            numeric = pd.to_numeric(field, errors="coerce")
            # ADR eligibility belongs to regression. Invalid ADR is represented as missing.
            if col != "ADR":
                invalid = field.notna() & (
                    ~np.isfinite(numeric) | (numeric < 0) | (numeric % 1 != 0)
                )
                if col in {"IsCanceled", "IsRepeatedGuest"}:
                    invalid |= numeric.notna() & ~numeric.isin([0, 1])
                if col == "ArrivalDateWeekNumber":
                    invalid |= numeric.notna() & ~numeric.between(1, 53)
                if col == "ArrivalDateYear":
                    invalid |= numeric.notna() & ~numeric.between(1, 9999)
                if col == "ArrivalDateDayOfMonth":
                    invalid |= numeric.notna() & ~numeric.between(1, 31)
                if invalid.any():
                    raise ValueError(f"{col} has invalid booking values")
            out[col] = numeric
        else:
            out[col] = out[col].map(missing_marker)
    if "Meal" in out.columns:
        out["Meal"] = out["Meal"].replace({"Undefined": "SC"})
    for col in ("MarketSegment", "DistributionChannel"):
        if col in out.columns:
            out[col] = out[col].replace({"Undefined": np.nan})
    if "ArrivalDateMonth" in out and (out["ArrivalDateMonth"].notna()
                                      & ~out["ArrivalDateMonth"].isin(MONTH_TO_NUM)).any():
        raise ValueError("ArrivalDateMonth must be an English month name")
    if all(col in out for col in DATE_COLUMNS):
        date = out.loc[:, list(DATE_COLUMNS)]
        complete = date.notna().all(axis=1)
        if complete.any():
            for year, month, day in date.loc[complete].itertuples(index=False, name=None):
                try:
                    calendar_date(int(year), MONTH_TO_NUM[month], int(day))
                except ValueError as exc:
                    raise ValueError("Invalid arrival date") from exc
    if require_booking_fields:
        for col in (*DATE_COLUMNS, "LeadTime", "Adults", "Babies",
                    "StaysInWeekendNights", "StaysInWeekNights"):
            if col not in out or out[col].isna().any():
                raise ValueError(f"{col} is required in the raw booking dataset")
    return out


def normalize_identifier(series: pd.Series) -> pd.Series:
    """Keep absent IDs missing and reject fractional or ambiguous identifiers."""
    def normalize(value):
        value = missing_marker(value)
        if pd.isna(value):
            return np.nan
        if isinstance(value, str) and not INTEGER_ID_TEXT.fullmatch(value):
            raise ValueError(f"{series.name} must be a nonnegative integer ID or missing: {value!r}")
        try:
            number = Decimal(str(value))
        except InvalidOperation:
            number = Decimal("NaN")
        if (not number.is_finite() or not 0 <= number <= 2**63 - 1
                or number != number.to_integral_value()):
            raise ValueError(f"{series.name} must be a nonnegative integer ID or missing: {value!r}")
        return str(int(number))

    return series.map(normalize)


def clean_training_data(df: pd.DataFrame, adr_max: float = 1000,
                        drop_zero_guests: bool = True, *,
                        task: str = "regression", regression_min_nights: int = 0,
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply task-specific eligibility. Defaults preserve the regression API."""
    if task not in {"regression", "classification", "clustering"}:
        raise ValueError(f"Unknown task {task!r}")
    out = standardize(df)
    log = [{"step": "raw rows", "rows_removed": 0, "rows_remaining": len(out)}]

    def _drop(mask: pd.Series, name: str):
        nonlocal out
        n = int(mask.sum())
        out = out.loc[~mask].copy()
        log.append({"step": name, "rows_removed": n, "rows_remaining": len(out)})

    if task == "regression":
        _drop(~np.isfinite(out["ADR"]), "drop missing or nonfinite ADR")
        _drop(out["ADR"] < 0, "drop negative ADR")
        _drop(out["ADR"] > adr_max, f"drop ADR above provisional cap {adr_max}")
        if regression_min_nights:
            nights = out["StaysInWeekendNights"] + out["StaysInWeekNights"]
            _drop(~nights.ge(regression_min_nights), "require known positive stay length")
    if task != "clustering" and drop_zero_guests:
        guests = out[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3)
        _drop(guests.eq(0), "drop bookings with known zero guests")

    out = out.reset_index(drop=True)
    return out, pd.DataFrame(log)
