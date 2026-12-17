import pandas as pd
import pytest

from stock_volatility.data import load_stock_data


def test_load_stock_data_normalizes_columns_and_sorts_dates(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame({" Date ": ["2024-01-02", "2024-01-01"], " Close ": [11, 10]}).to_csv(
        path, index=False
    )

    result = load_stock_data(path)

    assert list(result.columns) == ["date", "close"]
    assert result["date"].is_monotonic_increasing


def test_load_stock_data_rejects_missing_columns(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame({"date": ["2024-01-01"], "open": [10]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="close"):
        load_stock_data(path)
