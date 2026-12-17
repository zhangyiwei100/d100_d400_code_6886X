"""Preprocessing helpers for chronological price series."""

import numpy as np
import pandas as pd


def add_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``prices`` with close-to-close log returns added."""
    if "close" not in prices.columns:
        raise ValueError("prices must contain a 'close' column")
    close = pd.to_numeric(prices["close"], errors="coerce")
    if close.isna().any() or (close <= 0).any():
        raise ValueError("Close prices must be present and greater than zero")

    result = prices.copy()
    result["log_return"] = np.log(close).diff()
    return result
