"""Rolling and forward-looking volatility feature construction."""

from collections.abc import Sequence

import pandas as pd

from stock_volatility.preprocessing import add_log_returns


def create_volatility_features(
    prices: pd.DataFrame,
    windows: Sequence[int] = (5, 20),
    target_window: int = 5,
) -> pd.DataFrame:
    """Add rolling volatility features and a future-volatility target.

    Volatility is the rolling standard deviation of daily log returns, annualized
    using sqrt(252). The target at row t is computed from returns at t+1 onward.
    Rows without sufficient history or future observations contain NaNs.
    """
    if target_window < 1:
        raise ValueError("target_window must be at least 1")
    if not windows or any(window < 2 for window in windows):
        raise ValueError("windows must contain positive integers of at least 2")

    result = add_log_returns(prices)
    returns = result["log_return"]
    for window in windows:
        result[f"volatility_{window}"] = returns.rolling(window).std() * (252**0.5)

    future_returns = returns.iloc[::-1]
    future_volatility = future_returns.rolling(target_window).std() * (252**0.5)
    result["target_volatility"] = future_volatility.iloc[::-1].shift(-1)
    return result
