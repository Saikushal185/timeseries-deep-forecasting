"""Seeded synthetic hourly demand series with multiple seasonalities.

Mimics electricity/retail demand: an upward trend, a daily cycle (peaks in the
evening), a weekly cycle (weekdays > weekends), a holiday-style dip, and noise.
~2 years of hourly data so multi-horizon backtesting is meaningful.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def make(days: int = 730, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24
    t = np.arange(n)
    hour = t % 24
    dow = (t // 24) % 7

    trend = 100 + 0.01 * t
    daily = 20 * np.sin((hour - 8) / 24 * 2 * np.pi) + 10 * (hour > 17)
