"""Optional LSTM forecaster (PyTorch).

The sequence-model counterpart to the MLP in train.py: an LSTM encodes the
lookback window and a linear head emits the full horizon. Decoupled so the rest
of the project runs without torch. Install torch, then run this file.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "demand.csv"
LOOKBACK, HORIZON = 48, 24


def main() -> None:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        raise SystemExit("PyTorch not installed. `pip install torch` to run the "
                         "LSTM, or use the MLP path: python3 src/train.py")

    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    y = df["demand"].values.astype("float32")
    mu, sd = y.mean(), y.std()
    yn = (y - mu) / sd

    seqs, tgts = [], []
    for i in range(LOOKBACK, len(yn) - HORIZON):
        seqs.append(yn[i - LOOKBACK:i])
        tgts.append(yn[i:i + HORIZON])
    X = np.array(seqs)[:, :, None]
    Y = np.array(tgts)
    split = int(len(X) * 0.8)

    class LSTMForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, 64, batch_first=True)
            self.head = nn.Linear(64, HORIZON)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    model = LSTMForecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    dl = DataLoader(TensorDataset(torch.tensor(X[:split]),
                                  torch.tensor(Y[:split])),
                    batch_size=128, shuffle=True)
    for epoch in range(8):
        for xb, yb in dl:
            opt.zero_grad()
            lossf(model(xb), yb).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X[split:])).numpy()
    mae = np.mean(np.abs((pred - Y[split:]) * sd))
    print(f"LSTM held-out MAE: {mae:.2f}")


if __name__ == "__main__":
    main()
