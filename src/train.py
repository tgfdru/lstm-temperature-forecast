"""Training loop with early stopping that keeps a *deep copy* of the best weights."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .models import StackedLSTM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loader(X, y, batch, shuffle):
    ds = TensorDataset(torch.from_numpy(X).unsqueeze(-1), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device="cpu") -> np.ndarray:
    model.eval()
    xb = torch.from_numpy(X).unsqueeze(-1).to(device)
    return model(xb).cpu().numpy()


def train_lstm(Xtr, ytr, Xva, yva, *, seed=42, epochs=100, patience=10,
               lr=1e-3, batch=64, hidden=64, device="cpu", verbose=False):
    """Train on (Xtr, ytr); early-stop on validation MSE; return best model + history."""
    set_seed(seed)
    model = StackedLSTM(hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    loss_fn = nn.MSELoss()
    tr_loader = _loader(Xtr, ytr, batch, shuffle=True)

    best_val, best_state, bad = float("inf"), None, 0
    hist = {"train": [], "val": []}
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # LSTM stability
            opt.step()
            tot += loss.item() * len(xb)
        tr_mse = tot / len(Xtr)
        va_mse = float(np.mean((predict(model, Xva, device) - yva) ** 2))
        sched.step(va_mse)
        hist["train"].append(tr_mse)
        hist["val"].append(va_mse)
        if verbose:
            print(f"ep {ep+1:3d}  train {tr_mse:.4f}  val {va_mse:.4f}")

        if va_mse < best_val - 1e-6:
            best_val, bad = va_mse, 0
            # deepcopy: state_dict() returns references to live tensors, so a
            # shallow .copy() would silently track later (worse) weights.
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val"]) + 1)
    return model, hist
