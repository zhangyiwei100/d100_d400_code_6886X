
"""Data cleaning and target construction for stock volatility prediction."""

from pathlib import Path

import numpy as np
import pandas as pd

from stock_volatility.data import get_project_root


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic cleaning of the raw stock panel."""

    df = df.copy()

    # Standardise column names
    df.columns = df.columns.str.strip().str.lower()

    # Convert date to datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Remove rows without essential identifiers
    df = df.dropna(subset=["date", "ticker"])

    # Remove duplicate ticker-date observations
    df = df.drop_duplicates(
        subset=["ticker", "date"],
        keep="first"
    )

    # Sort observations chronologically within each ticker
    df = df.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    return df


def construct_volatility_target(
    df: pd.DataFrame,
    horizon: int = 5
) -> pd.DataFrame:
    """Construct future realised volatility for each stock.

    Target at date t:
        sqrt(sum of squared daily returns from t+1 to t+horizon)
    """

    df = df.copy()

    df = df.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    # Daily adjusted-close returns
    df["return_1d"] = (
        df.groupby("ticker")["adj_close"]
        .pct_change(fill_method=None)
    )

    # Future realised volatility
    future_squared_returns = pd.DataFrame(
        {
            f"future_sq_return_{k}": (
                df.groupby("ticker")["return_1d"]
                .shift(-k) ** 2
            )
            for k in range(1, horizon + 1)
        },
        index=df.index
    )

    df[f"target_volatility_{horizon}d"] = np.sqrt(
        future_squared_returns.sum(axis=1, min_count=horizon)
    )

    return df


def prepare_dataset(
    df: pd.DataFrame,
    horizon: int = 5
) -> pd.DataFrame:
    """Clean the raw data and construct the volatility target."""

    df = clean_raw_data(df)

    df = construct_volatility_target(
        df,
        horizon=horizon
    )

    # Exclude the S&P 500 index from the individual-stock target panel.
    # It can be retained separately for future market features.
    df = df[df["ticker"] != "^GSPC"].copy()

    # Remove observations without a complete future target
    df = df.dropna(
        subset=[f"target_volatility_{horizon}d"]
    )

    return df.reset_index(drop=True)


def save_prepared_data(
    df: pd.DataFrame,
    filename: str = "prepared_v1.csv"
) -> Path:
    """Save the prepared dataset as a CSV file."""

    output_path = (
        get_project_root()
        / "data"
        / filename
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    return output_path