
"""Functions for loading the project's raw dataset."""

from pathlib import Path

import pandas as pd


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parents[2]


def load_data() -> pd.DataFrame:
    """Load the raw stock panel dataset."""

    data_path = (
        get_project_root()
        / "data"
        / "raw"
        / "stock_panel_raw.csv"
    )

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found: {data_path}"
        )

    return pd.read_csv(data_path)

