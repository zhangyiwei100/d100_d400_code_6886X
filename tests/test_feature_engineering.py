import pandas as pd
import pytest

from stock_volatility.feature_engineering import create_volatility_features


def test_features_include_rolling_volatility_and_future_target():
    prices = pd.DataFrame({"close": [100, 101, 100, 102, 101, 104, 103, 105]})

    result = create_volatility_features(prices, windows=(2,), target_window=2)

    assert "volatility_2" in result
    assert "target_volatility" in result
    assert pd.isna(result.loc[0, "volatility_2"])
    assert pd.notna(result.loc[0, "target_volatility"])
    assert pd.isna(result.loc[len(result) - 1, "target_volatility"])


def test_features_reject_invalid_window():
    with pytest.raises(ValueError, match="windows"):
        create_volatility_features(pd.DataFrame({"close": [10, 11]}), windows=(1,))
