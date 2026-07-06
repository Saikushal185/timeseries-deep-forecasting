# 📈 Time-Series Deep Forecasting

Multi-horizon (24-hours-ahead) demand forecasting with a **neural network**,
benchmarked honestly against a strong **seasonal-naive** baseline using proper
chronological backtesting. A PyTorch **LSTM** is included as the sequence-model
upgrade.

## What this project demonstrates
- **Supervised windowing** — sliding lookback windows + cyclical calendar
  features, predicting all 24 horizons at once (direct multi-output).
- **Neural forecasting** — an MLP regressor (runs anywhere) and an optional
  **LSTM** (`src/lstm_torch.py`) that encodes the sequence.
- **Honest evaluation** — strict chronological 80/20 split, compared against
  seasonal-naive (a baseline that beats many "fancy" models in practice).
- **Multi-seasonality data** — generator bakes in trend + daily + weekly cycles
  so the forecasting problem is realistic.

## Demo

```text
$ python3 src/train.py
Lookback=48h  Horizon=24h  test windows=3490
  seasonal_naive   MAE=  18.04  RMSE=  22.23  MAPE=7.14%
  neural_mlp       MAE=   4.69  RMSE=   5.87  MAPE=1.85%

Neural MLP cuts MAE by 74.0% vs seasonal-naive -> reports/forecast.png
```

The neural model cuts MAE by **~74%** versus seasonal-naive by learning the
interaction between recent load and the calendar position of the forecast
