#!/usr/bin/env bash
# Generate the demand series and backtest the neural forecaster vs baselines.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_data.py
python3 src/train.py
echo ""
echo "Optional LSTM (needs torch):  python3 src/lstm_torch.py"
echo "See reports/forecast.png and reports/metrics.json"
