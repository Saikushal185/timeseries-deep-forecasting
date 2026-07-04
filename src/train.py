"""Train + backtest a neural multi-horizon forecaster against baselines.

Models:
  - Seasonal-naive: forecast = value 24h ago (strong baseline for daily data).
  - Neural MLP: multi-output regressor predicting all 24 horizons at once.
  - (optional) LSTM in lstm_torch.py when torch is installed.

Evaluation is a strict chronological split with multi-horizon MAE/RMSE/MAPE.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from features import HORIZON, LOOKBACK, make_windows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "demand.csv"
REPORTS = ROOT / "reports"


def metrics(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "MAPE_pct": round(mape, 2)}


def main() -> None:
    if not DATA.exists():
        raise SystemExit("Run: python3 src/generate_data.py")
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    X, Y = make_windows(df)

    split = int(len(X) * 0.8)
    Xtr, Xte, Ytr, Yte = X[:split], X[split:], Y[:split], Y[split:]

    # Seasonal-naive: last value 24h ago == last element of the lookback window.
    naive = np.repeat(Xtr[:, LOOKBACK - 1:LOOKBACK], HORIZON, axis=1)
    naive_te = np.repeat(Xte[:, LOOKBACK - 1:LOOKBACK], HORIZON, axis=1)

    scaler = StandardScaler().fit(Xtr)
    mlp = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu",
                       alpha=1e-3, max_iter=200, early_stopping=True,
                       n_iter_no_change=8, random_state=42)
    mlp.fit(scaler.transform(Xtr), Ytr)
    pred = mlp.predict(scaler.transform(Xte))

    results = {
        "seasonal_naive": metrics(Yte, naive_te),
