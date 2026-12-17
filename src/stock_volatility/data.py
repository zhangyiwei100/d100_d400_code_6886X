"""Loading and validating stock-price data."""

from pathlib import Path

import pandas as pd


_REQUIRED_COLUMNS = {"date", "close"}


def load_stock_data(path: str | Path) -> pd.DataFrame:
    """Load a CSV with date and close columns, returning normalized, sorted data.

    Extra columns are preserved. Column names are stripped and lowercased.
    Invalid dates or non-positive/missing close values raise ``ValueError``.
    """
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Date column contains invalid or missing values")
    if frame["close"].isna().any() or (frame["close"] <= 0).any():
        raise ValueError("Close prices must be present and greater than zero")

    return frame.sort_values("date").reset_index(drop=True)
