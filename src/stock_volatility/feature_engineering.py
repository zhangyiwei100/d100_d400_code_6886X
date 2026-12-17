"""Rolling and forward-looking volatility feature construction."""


"""Feature engineering for stock volatility prediction."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class RollingFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Custom sklearn transformer for generating:

    1. Lagged returns
    2. Rolling momentum
    3. Rolling historical volatility

    Features are calculated independently for each ticker
    using information available at date t and earlier.
    """

    def __init__(
        self,
        return_col="return_1d",
        ticker_col="ticker",
        date_col="date",
        return_lags=(1,),
        momentum_windows=(5, 10, 20),
        volatility_windows=(5, 10, 20),
    ):
        self.return_col = return_col
        self.ticker_col = ticker_col
        self.date_col = date_col
        self.return_lags = return_lags
        self.momentum_windows = momentum_windows
        self.volatility_windows = volatility_windows

    def fit(self, X, y=None):
        """Validate input data and record feature names."""

        required_cols = [
            self.return_col,
            self.ticker_col,
            self.date_col,
        ]

        missing_cols = [
            col for col in required_cols if col not in X.columns
        ]

        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}"
            )

        if X[self.ticker_col].isna().any():
            raise ValueError("Ticker column contains missing values.")

        if X[self.date_col].isna().any():
            raise ValueError("Date column contains missing values.")

        windows = (
            list(self.momentum_windows)
            + list(self.volatility_windows)
        )

        if any(w <= 1 for w in windows):
            raise ValueError("Rolling windows must be greater than 1.")

        if any(lag < 1 for lag in self.return_lags):
            raise ValueError("Return lags must be positive.")

        self.feature_names_in_ = np.asarray(
            X.columns, dtype=object
        )

        self.n_features_in_ = X.shape[1]

        self.generated_features_ = (
            [f"return_lag_{lag}" for lag in self.return_lags]
            + [f"momentum_{w}d" for w in self.momentum_windows]
            + [f"volatility_{w}d" for w in self.volatility_windows]
        )

        return self

    def transform(self, X):
        """Generate rolling features while preserving original rows."""

        check_is_fitted(self, "generated_features_")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        missing_cols = [
            col for col in self.feature_names_in_
            if col not in X.columns
        ]

        if missing_cols:
            raise ValueError(
                f"Missing fitted input columns: {missing_cols}"
            )

        data = X.copy()

        if data.duplicated(
            subset=[self.ticker_col, self.date_col]
        ).any():
            raise ValueError("Duplicate ticker-date observations found.")

        data[self.date_col] = pd.to_datetime(data[self.date_col])

        data[self.return_col] = pd.to_numeric(
            data[self.return_col], errors="raise"
        )

        # Preserve original row order
        data["_original_order"] = np.arange(len(data))

        # Sort chronologically within each ticker
        data = data.sort_values(
            [self.ticker_col, self.date_col]
        ).copy()

        grouped = data.groupby(
            self.ticker_col,
            sort=False
        )[self.return_col]

        # --------------------------------
        # 1. Lagged Returns
        # --------------------------------

        for lag in self.return_lags:
            data[f"return_lag_{lag}"] = grouped.shift(lag)

        # --------------------------------
        # 2. Rolling Momentum
        # --------------------------------

        for window in self.momentum_windows:

            data[f"momentum_{window}d"] = (
                data.groupby(self.ticker_col)[self.return_col]
                .transform(
                    lambda s: (
                        (1 + s)
                        .rolling(
                            window=window,
                            min_periods=window
                        )
                        .apply(np.prod, raw=True)
                        - 1
                    )
                )
            )

        # --------------------------------
        # 3. Rolling Volatility
        # --------------------------------

        for window in self.volatility_windows:

            data[f"volatility_{window}d"] = (
                data.groupby(self.ticker_col)[self.return_col]
                .transform(
                    lambda s: s.rolling(
                        window=window,
                        min_periods=window
                    ).std()
                )
            )

        # Restore original row order
        data = data.sort_values("_original_order")

        data = data.drop(columns="_original_order")

        return data

    def get_feature_names_out(self, input_features=None):
        """Return all output feature names."""

        check_is_fitted(self, "generated_features_")

        input_features = (
            self.feature_names_in_
            if input_features is None
            else np.asarray(input_features, dtype=object)
        )

        return np.concatenate([
            input_features,
            np.asarray(self.generated_features_, dtype=object)
        ])














def create_daily_volatility_features(
    df: pd.DataFrame,
    return_col: str = "return_1d",
) -> pd.DataFrame:
    """
    Create daily volatility proxy features.

    Features:
        abs_return_1d: Absolute daily return.
        squared_return_1d: Squared daily return.
    """

    data = df.copy()

    if return_col not in data.columns:
        raise ValueError(
            f"Missing required column: {return_col}"
        )

    data["abs_return_1d"] = data[return_col].abs()

    data["squared_return_1d"] = data[return_col] ** 2

    return data




























def create_volume_features(
    df: pd.DataFrame,
    volume_col: str = "volume",
    ticker_col: str = "ticker",
    date_col: str = "date",
    windows=(5, 20),
) -> pd.DataFrame:
    """
    Construct trading activity features.

    Features:
        log_volume: Log-transformed daily volume.
        volume_change_5d: Relative volume change against
                          the previous 5-day average.
        volume_change_20d: Relative volume change against
                           the previous 20-day average.
    """

    data = df.copy()

    # Validate required columns
    required_cols = [volume_col, ticker_col, date_col]

    missing_cols = [
        col for col in required_cols
        if col not in data.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    if any(window < 1 for window in windows):
        raise ValueError("Windows must be positive integers.")

    # Validate volume
    data[volume_col] = pd.to_numeric(
        data[volume_col],
        errors="raise"
    )

    if (data[volume_col].dropna() < 0).any():
        raise ValueError("Volume cannot be negative.")

    # Preserve original row order
    data["_original_order"] = np.arange(len(data))

    # Sort chronologically within each ticker
    data = data.sort_values(
        [ticker_col, date_col]
    ).copy()

    # 1. Log-transformed volume
    data["log_volume"] = np.log1p(data[volume_col])

    # 2. Historical relative volume changes
    grouped_volume = data.groupby(
        ticker_col,
        sort=False
    )[volume_col]

    for window in windows:

        previous_mean = grouped_volume.transform(
            lambda s: s.shift(1).rolling(
                window=window,
                min_periods=window
            ).mean()
        )

        data[f"volume_change_{window}d"] = (
            data[volume_col] / previous_mean - 1
        )

    # Restore original row order
    data = data.sort_values("_original_order")

    data = data.drop(columns="_original_order")

    return data

























def create_market_features(
    market_df: pd.DataFrame,
    date_col: str = "date",
    price_col: str = "adj_close",
    volume_col: str = "volume",
    volatility_windows=(5, 10, 20),
) -> pd.DataFrame:
    """
    Construct market-level explanatory features from S&P 500 data.

    Features:
        market_return_1d
        market_volatility_5d
        market_volatility_10d
        market_volatility_20d
        market_log_volume
    """

    market = market_df.copy()

    # Validate required columns
    required_cols = [date_col, price_col, volume_col]

    missing_cols = [
        col for col in required_cols
        if col not in market.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    # Convert and sort dates
    market[date_col] = pd.to_datetime(
        market[date_col],
        errors="coerce"
    )

    market = market.dropna(subset=[date_col])

    market = market.sort_values(date_col).copy()

    # Ensure one observation per date
    market = market.drop_duplicates(
        subset=[date_col],
        keep="first"
    )

    # Convert numerical columns
    market[price_col] = pd.to_numeric(
        market[price_col],
        errors="coerce"
    )

    market[volume_col] = pd.to_numeric(
        market[volume_col],
        errors="coerce"
    )

    # 1. Daily market return
    market["market_return_1d"] = (
        market[price_col].pct_change(fill_method=None)
    )

    # 2. Rolling market volatility
    for window in volatility_windows:

        market[f"market_volatility_{window}d"] = (
            market["market_return_1d"]
            .rolling(
                window=window,
                min_periods=window
            )
            .std()
        )

    # 3. Log-transformed market volume
    market["market_log_volume"] = np.log1p(
        market[volume_col].clip(lower=0)
    )

    feature_cols = [
        date_col,
        "market_return_1d",
        *[
            f"market_volatility_{window}d"
            for window in volatility_windows
        ],
        "market_log_volume",
    ]

    return market[feature_cols].copy()
