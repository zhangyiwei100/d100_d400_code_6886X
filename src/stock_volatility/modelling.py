"""Baseline time-ordered model training."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[RandomForestRegressor, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Fit a random-forest baseline using a chronological holdout split.

    Returns ``(model, X_train, X_test, y_train, y_test)`` so evaluation can be
    performed on the latest observations without shuffling time.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if len(features) != len(target):
        raise ValueError("features and target must have the same number of rows")
    if len(features) < 3:
        raise ValueError("at least three observations are required")
    if features.isna().any().any() or target.isna().any():
        raise ValueError("features and target must not contain missing values")

    split = int(len(features) * (1 - test_size))
    if split < 1 or split >= len(features):
        raise ValueError("test_size leaves an empty train or test set")
    x_train, x_test = features.iloc[:split], features.iloc[split:]
    y_train, y_test = target.iloc[:split], target.iloc[split:]

    model = RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1)
    model.fit(x_train, y_train)
    return model, x_train, x_test, y_train, y_test
