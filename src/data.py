"""Data loading, chronological splitting, scaling and windowing for the
Daily Minimum Temperatures (Melbourne, 1981-1990) dataset."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "daily-min-temperatures.csv"
)

# Chronological split: 6 years train, 2 years validation, 2 unseen years test.
TRAIN_END = "1986-12-31"
VAL_END = "1988-12-31"  # test = 1989-01-01 .. 1990-12-31


def load_series(path_or_url: str = DATA_URL) -> pd.Series:
    """Load the CSV into a daily, gap-free float Series indexed by date."""
    df = pd.read_csv(path_or_url, parse_dates=["Date"])
    s = df.set_index("Date")["Temp"].astype(float)
    # Reindex to a full daily calendar (the source omits 31 Dec in leap years)
    # and fill any gaps by time interpolation so the windows stay contiguous.
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full).interpolate(method="time")


@dataclass
class Scaler:
    """Standard scaler fitted on the training period only (no leakage)."""
    mean: float = 0.0
    std: float = 1.0

    def fit(self, x: np.ndarray) -> "Scaler":
        self.mean, self.std = float(x.mean()), float(x.std())
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


def make_windows(values: np.ndarray, target_idx: np.ndarray, window: int):
    """For every target position t, X = values[t-window:t], y = values[t].

    Windows may reach back into the previous split (e.g. the first test day uses
    the last 30 validation days). That is legitimate: those days are already
    observed at forecast time; only the *targets* are kept disjoint per split.
    """
    X = np.stack([values[t - window:t] for t in target_idx])
    y = values[target_idx]
    return X.astype(np.float32), y.astype(np.float32)


def split_indices(s: pd.Series, window: int):
    """Return integer target indices for train / val / test periods."""
    idx = np.arange(len(s))
    dates = s.index
    train = idx[(dates <= TRAIN_END) & (idx >= window)]
    val = idx[(dates > TRAIN_END) & (dates <= VAL_END)]
    test = idx[dates > VAL_END]
    return train, val, test
