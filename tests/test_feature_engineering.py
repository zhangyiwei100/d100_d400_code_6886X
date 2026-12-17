from stock_volatility.feature_engineering import RollingFeatureTransformer


import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError

from stock_volatility.feature_engineering import (
    RollingFeatureTransformer
)


# ==========================================
# Helper: Create Test Dataset
# ==========================================

def make_test_data(shuffle=False):

    rows = []

    dates = pd.date_range(
        "2023-01-01",
        periods=5,
        freq="B"
    )

    returns = {
        "AAPL": [0.01, 0.02, 0.03, 0.04, 0.05],
        "MSFT": [0.10, 0.08, 0.06, 0.04, 0.02],
    }

    for ticker, values in returns.items():

        for date, value in zip(dates, values):

            rows.append({
                "date": date,
                "ticker": ticker,
                "return_1d": value
            })

    df = pd.DataFrame(rows)

    if shuffle:
        df = df.sample(
            frac=1,
            random_state=42
        ).reset_index(drop=True)

    return df


# ==========================================
# Test 1: Lagged Returns
# ==========================================

def test_lagged_returns():

    df = make_test_data()

    transformer = RollingFeatureTransformer(
        return_lags=(1,),
        momentum_windows=(2,),
        volatility_windows=(2,)
    )

    result = transformer.fit_transform(df)

    aapl = result[result["ticker"] == "AAPL"]

    assert np.isnan(
        aapl.iloc[0]["return_lag_1"]
    )

    assert np.isclose(
        aapl.iloc[1]["return_lag_1"],
        0.01
    )

    assert np.isclose(
        aapl.iloc[2]["return_lag_1"],
        0.02
    )


# ==========================================
# Test 2: Rolling Momentum
# ==========================================

@pytest.mark.parametrize(
    "window",
    [2, 3, 4]
)
def test_rolling_momentum(window):

    df = make_test_data()

    transformer = RollingFeatureTransformer(
        return_lags=(1,),
        momentum_windows=(window,),
        volatility_windows=(2,)
    )

    result = transformer.fit_transform(df)

    aapl = result[
        result["ticker"] == "AAPL"
    ].reset_index(drop=True)

    expected = (
        np.prod(
            1 + np.array([0.01, 0.02, 0.03][:window])
        ) - 1
    )

    assert np.isnan(
        aapl.iloc[window - 2]["momentum_{}d".format(window)]
    )

    assert np.isclose(
        aapl.iloc[window - 1]["momentum_{}d".format(window)],
        expected
    )


# ==========================================
# Test 3: Rolling Historical Volatility
# ==========================================

@pytest.mark.parametrize(
    "window",
    [2, 3, 4]
)
def test_rolling_volatility(window):

    df = make_test_data()

    transformer = RollingFeatureTransformer(
        return_lags=(1,),
        momentum_windows=(2,),
        volatility_windows=(window,)
    )

    result = transformer.fit_transform(df)

    aapl = result[
        result["ticker"] == "AAPL"
    ].reset_index(drop=True)

    expected = np.std(
        [0.01, 0.02, 0.03][:window],
        ddof=1
    )

    assert np.isnan(
        aapl.iloc[window - 2][f"volatility_{window}d"]
    )

    assert np.isclose(
        aapl.iloc[window - 1][f"volatility_{window}d"],
        expected
    )


# ==========================================
# Test 4: Ticker Independence
# ==========================================

def test_ticker_independence():

    df = make_test_data()

    transformer = RollingFeatureTransformer(
        return_lags=(1,),
        momentum_windows=(2,),
        volatility_windows=(2,)
    )

    result = transformer.fit_transform(df)

    msft = result[
        result["ticker"] == "MSFT"
    ].reset_index(drop=True)

    assert np.isnan(
        msft.iloc[0]["return_lag_1"]
    )

    assert np.isclose(
        msft.iloc[1]["return_lag_1"],
        0.10
    )


# ==========================================
# Test 5: Shuffled Input Order
# ==========================================

def test_shuffled_input_order():

    df = make_test_data(shuffle=True)

    transformer = RollingFeatureTransformer(
        return_lags=(1,),
        momentum_windows=(2,),
        volatility_windows=(2,)
    )

    result = transformer.fit_transform(df)

    for ticker, values in {
        "AAPL": [0.01, 0.02, 0.03, 0.04, 0.05],
        "MSFT": [0.10, 0.08, 0.06, 0.04, 0.02]
    }.items():

        stock = result[
            result["ticker"] == ticker
        ].sort_values("date").reset_index(drop=True)

        expected_lags = [np.nan] + values[:-1]

        np.testing.assert_allclose(
            stock["return_lag_1"].to_numpy(),
            np.array(expected_lags),
            equal_nan=True
        )

        expected_momentum = [
            np.nan,
            (1 + values[0]) * (1 + values[1]) - 1,
            (1 + values[1]) * (1 + values[2]) - 1,
            (1 + values[2]) * (1 + values[3]) - 1,
            (1 + values[3]) * (1 + values[4]) - 1
        ]

        np.testing.assert_allclose(
            stock["momentum_2d"].to_numpy(),
            np.array(expected_momentum),
            equal_nan=True
        )


# ==========================================
# Test 6: Missing Required Columns
# ==========================================

def test_missing_required_columns():

    df = make_test_data()

    df = df.drop(columns=["ticker"])

    transformer = RollingFeatureTransformer()

    with pytest.raises(ValueError):
        transformer.fit(df)


# ==========================================
# Test 7: Duplicate Ticker-Date
# ==========================================

def test_duplicate_ticker_date():

    df = make_test_data()

    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    transformer = RollingFeatureTransformer()

    transformer.fit(df)

    with pytest.raises(ValueError):
        transformer.transform(df)


# ==========================================
# Test 8: Transform Without Fit
# ==========================================

def test_transform_without_fit():

    df = make_test_data()

    transformer = RollingFeatureTransformer()

    with pytest.raises(NotFittedError):
        transformer.transform(df)


# ==========================================
# Test 9: Invalid Rolling Window
# ==========================================

@pytest.mark.parametrize(
    "window",
    [0, 1, -1]
)
def test_invalid_rolling_window(window):

    df = make_test_data()

    transformer = RollingFeatureTransformer(
        momentum_windows=(window,)
    )

    with pytest.raises(ValueError):
        transformer.fit(df)
