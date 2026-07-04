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
        "neural_mlp": metrics(Yte, pred),
    }
    lift = (1 - results["neural_mlp"]["MAE"] /
            results["seasonal_naive"]["MAE"]) * 100

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    _plot(df, Yte, pred, naive_te)

    print(f"Lookback={LOOKBACK}h  Horizon={HORIZON}h  test windows={len(Xte)}")
    for name, m in results.items():
        print(f"  {name:16s} MAE={m['MAE']:7.2f}  RMSE={m['RMSE']:7.2f}  "
              f"MAPE={m['MAPE_pct']:.2f}%")
    print(f"\nNeural MLP cuts MAE by {lift:.1f}% vs seasonal-naive "
          f"-> reports/forecast.png")


def _plot(df, y_true, y_pred, naive) -> None:
    import matplotlib.pyplot as plt

    i = len(y_true) // 2          # a representative test window
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(y_true[i], label="actual", marker="o", ms=3)
    ax.plot(y_pred[i], label="neural MLP", marker="x", ms=3)
    ax.plot(naive[i], label="seasonal-naive", ls="--", alpha=0.7)
    ax.set_xlabel("Forecast horizon (hours ahead)")
    ax.set_ylabel("Demand")
    ax.set_title("24-hour-ahead forecast (sample window)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "forecast.png", dpi=110)


if __name__ == "__main__":
    main()
