"""Reference forecasters the LSTM must beat. All operate on the same windows."""
import numpy as np
from sklearn.linear_model import RidgeCV


def persistence(X: np.ndarray) -> np.ndarray:
    """Tomorrow = today (last value of the window)."""
    return X[:, -1]


def mean_7day(X: np.ndarray) -> np.ndarray:
    """Tomorrow = mean of the last 7 days."""
    return X[:, -7:].mean(axis=1)


def fit_ridge(Xtr: np.ndarray, ytr: np.ndarray) -> RidgeCV:
    """Linear autoregression on the lag window; alpha chosen by built-in CV."""
    return RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xtr, ytr)
