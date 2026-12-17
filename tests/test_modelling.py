import pandas as pd
import pytest

from stock_volatility.modelling import train_model


def test_train_model_splits_in_time_order():
    features = pd.DataFrame({"x": range(10)})
    target = pd.Series(range(10))

    model, x_train, x_test, y_train, y_test = train_model(features, target, test_size=0.2)

    assert len(x_train) == len(y_train) == 8
    assert len(x_test) == len(y_test) == 2
    assert x_train.index.max() < x_test.index.min()
    assert model.predict(x_test).shape == (2,)


def test_train_model_rejects_missing_values():
    features = pd.DataFrame({"x": [1.0, None, 3.0]})
    target = pd.Series([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="missing"):
        train_model(features, target)
