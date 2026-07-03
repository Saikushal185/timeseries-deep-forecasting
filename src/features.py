"""Windowing + calendar features shared by the models and backtester."""

import numpy as np
import pandas as pd

LOOKBACK = 48     # hours of history fed to the model
HORIZON = 24      # hours to forecast


def calendar(ts: pd.Series) -> np.ndarray:
    """Cyclical hour-of-day and day-of-week encodings."""
    h, d = ts.dt.hour.values, ts.dt.dayofweek.values
    return np.column_stack([
        np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7),
    ])


def make_windows(df: pd.DataFrame, lookback: int = LOOKBACK,
                 horizon: int = HORIZON):
    """Build (X, Y) supervised windows.

    X = [past `lookback` demand values | calendar features at forecast origin]
    Y = next `horizon` demand values.
    """
    y = df["demand"].values
    cal = calendar(df["timestamp"])
    X, Y = [], []
    for i in range(lookback, len(df) - horizon):
        X.append(np.concatenate([y[i - lookback:i], cal[i]]))
        Y.append(y[i:i + horizon])
    return np.array(X), np.array(Y)
