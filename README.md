# Stock Volatility Project

A small Python project for exploring historical stock prices, engineering rolling-volatility features, and training a baseline forecasting model. No market data is included; provide a CSV file with at least `date` and `close` columns.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Place a CSV at `data/raw/prices.csv`, then run the notebooks in order from `notebooks/`. The loader accepts date and close column names in any capitalization. Keep downloaded/raw data out of version control.

## Project layout

- `src/stock_volatility/data.py`: CSV loading and input validation.
- `preprocessing.py`: chronological ordering and log returns.
- `feature_engineering.py`: rolling and forward realized volatility features.
- `modelling.py`: time-ordered train/test split and baseline regressor.
- `evaluation.py`: regression metrics.
- `notebooks/`: exploratory analysis through model evaluation.
- `tests/`: focused unit tests.

Volatility estimates depend on the chosen sampling frequency and window. This project is educational and is not investment advice.
