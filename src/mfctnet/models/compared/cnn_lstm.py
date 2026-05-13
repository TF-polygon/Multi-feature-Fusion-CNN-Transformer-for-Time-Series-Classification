from __future__ import annotations

import torch.nn as nn


class CNNLSTM(nn.Module):
    def __init__(self, num_classes: int = 2, input_size: int = 48, hidden_size: int = 128):
        super().__init__()
        self.cnn_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        feat_size = input_size // 4
        self.lstm = nn.LSTM(
            input_size=64 * feat_size * feat_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        b = x.size(0)
        x = self.cnn_block(x).view(b, -1).unsqueeze(1)
        _, (h_n, _) = self.lstm(x)
        return self.classifier(h_n.squeeze(0))


def cnn_lstm(num_classes: int = 2, input_size: int = 48) -> CNNLSTM:
    return CNNLSTM(num_classes=num_classes, input_size=input_size)
