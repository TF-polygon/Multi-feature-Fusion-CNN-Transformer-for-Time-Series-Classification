from __future__ import annotations

import torch.nn as nn


class CryptocurrencyLSTM(nn.Module):
    def __init__(
        self,
        input_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.classifier(h_n[-1])


def lstm(input_features: int, num_classes: int = 2, hidden_size: int = 128, num_layers: int = 2) -> CryptocurrencyLSTM:
    return CryptocurrencyLSTM(
        input_features=input_features,
        num_classes=num_classes,
        hidden_size=hidden_size,
        num_layers=num_layers,
    )
