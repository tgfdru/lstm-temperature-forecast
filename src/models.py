"""Two-layer stacked LSTM regressor for one-step-ahead forecasting."""
import torch
import torch.nn as nn


class StackedLSTM(nn.Module):
    """Input (batch, window, 1) -> LSTM(64) -> LSTM(64) -> Linear -> next-day value."""

    def __init__(self, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=layers,      # 2 = stacked: layer 2 reads layer 1's hidden sequence
            dropout=dropout,        # applied between the two LSTM layers
            batch_first=True,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)               # (batch, window, hidden)
        return self.head(out[:, -1]).squeeze(-1)  # last time step -> scalar
