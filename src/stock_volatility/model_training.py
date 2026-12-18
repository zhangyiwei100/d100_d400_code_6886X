
"""Functions for sample splitting and model training."""

import numpy as np
import pandas as pd


def split_panel_data(
    df: pd.DataFrame,
    date_col: str = "date",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    purge_days: int = 5,
) -> dict:
    """
    Split panel data chronologically into train, validation and test sets.

    Splitting is performed by unique trading dates, ensuring that all
    stocks observed on the same date belong to the same dataset.

    A purge gap is applied between consecutive datasets to prevent
    overlapping future target windows.

    Parameters
    ----------
    df : pd.DataFrame
        Prepared panel dataset.
    date_col : str
        Name of the date column.
    train_size : float
        Proportion allocated to training.
    val_size : float
        Proportion allocated to validation.
    test_size : float
        Proportion allocated to testing.
    purge_days : int
        Number of trading dates excluded at each split boundary.

    Returns
    -------
    dict
        Dictionary containing train, validation, test and purged data.
    """

    # 1. Validate inputs
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("Train, validation and test sizes must sum to 1.")

    if min(train_size, val_size, test_size) <= 0:
        raise ValueError("All split proportions must be positive.")

    if purge_days < 0:
        raise ValueError("purge_days must be non-negative.")

    if date_col not in df.columns:
        raise ValueError(f"Missing date column: {date_col}")

    # 2. Sort data chronologically
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col])
    data = data.sort_values(
        [date_col, "ticker"]
    ).reset_index(drop=True)

    # 3. Obtain unique trading dates
    unique_dates = np.sort(data[date_col].unique())
    n_dates = len(unique_dates)

    # 4. Calculate split boundaries
    train_end = int(n_dates * train_size)
    val_end = int(n_dates * (train_size + val_size))

    if train_end <= 0 or val_end >= n_dates:
        raise ValueError("Invalid split boundaries.")

    if train_end + purge_days >= val_end:
        raise ValueError("Insufficient dates for validation after purging.")

    if val_end + purge_days >= n_dates:
        raise ValueError("Insufficient dates for test after purging.")

    # 5. Define date ranges
    train_dates = unique_dates[:train_end]

    val_dates = unique_dates[
        train_end + purge_days:val_end
    ]

    test_dates = unique_dates[
        val_end + purge_days:
    ]

    purged_dates = np.concatenate([
        unique_dates[train_end:train_end + purge_days],
        unique_dates[val_end:val_end + purge_days],
    ])

    # 6. Split the panel dataset
    train_df = data[
        data[date_col].isin(train_dates)
    ].copy()

    val_df = data[
        data[date_col].isin(val_dates)
    ].copy()

    test_df = data[
        data[date_col].isin(test_dates)
    ].copy()

    purged_df = data[
        data[date_col].isin(purged_dates)
    ].copy()

    return {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
        "purged": purged_df,
    }


def get_split_summary(
    splits: dict,
    date_col: str = "date",
) -> pd.DataFrame:
    """
    Generate a summary of the chronological data splits.
    """

    rows = []

    for name in ["train", "validation", "test", "purged"]:
        part = splits[name]

        rows.append({
            "Dataset": name.capitalize(),
            "Start Date": part[date_col].min(),
            "End Date": part[date_col].max(),
            "Observations": len(part),
            "Trading Dates": part[date_col].nunique(),
        })

    return pd.DataFrame(rows)




















from stock_volatility.data import get_project_root
def load_feature_engineered_data(
    filename: str = "feature_engineered_v1.csv"
) -> pd.DataFrame:
    """
    Load the complete feature-engineered dataset for modelling.

    Returns
    -------
    pd.DataFrame
        Complete feature-engineered stock panel dataset.
    """

    data_path = (
        get_project_root()
        / "data"
        / "processed"
        / filename
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Feature-engineered dataset not found: {data_path}"
        )

    df = pd.read_csv(
        data_path,
        parse_dates=["date"]
    )

    df = df.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)

    return df























from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted
from scipy.sparse import issparse


class GammaElasticNetRegressor(RegressorMixin, BaseEstimator):
    """Gamma GLM with elastic net regularisation."""

    def __init__(
        self,
        alpha=0.1,
        l1_ratio=0.5,
        max_iter=1000
    ):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter

    def fit(self, X, y):
        import statsmodels.api as sm

        if issparse(X):
            X = X.toarray()

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        if np.any(y <= 0):
            raise ValueError("Gamma regression requires positive targets.")

        self.n_features_in_ = X.shape[1]

        # Add an intercept
        X = np.column_stack([np.ones(len(X)), X])

        # Exclude intercept from regularisation
        penalty = np.full(X.shape[1], self.alpha)
        penalty[0] = 0.0

        model = sm.GLM(
            y,
            X,
            family=sm.families.Gamma(
                link=sm.families.links.Log()
            )
        )

        start_params = np.zeros(X.shape[1])
        start_params[0] = np.log(y.mean())

        result = model.fit_regularized(
            method="elastic_net",
            alpha=penalty,
            L1_wt=self.l1_ratio,
            maxiter=self.max_iter,
            start_params=start_params,
            refit=False
        )

        self.intercept_ = result.params[0]
        self.coef_ = result.params[1:]

        return self

    def predict(self, X):

        check_is_fitted(self, ["coef_", "intercept_"])

        if issparse(X):
            X = X.toarray()

        X = np.asarray(X, dtype=float)

        return np.exp(
            self.intercept_ + X @ self.coef_
        )