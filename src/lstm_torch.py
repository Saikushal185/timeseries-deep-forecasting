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
