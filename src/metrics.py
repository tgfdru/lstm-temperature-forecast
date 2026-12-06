"""Regression metrics in original units (degrees C)."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def report(y_true, y_pred) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }
