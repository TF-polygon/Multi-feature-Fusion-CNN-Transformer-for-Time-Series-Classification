from __future__ import annotations

import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(
        self,
        out_channels: int,
        in_channels: int = 3,
        input_size: int = 48,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv_final = nn.Conv2d(128, out_channels, kernel_size=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(dropout)
        self.output_H = input_size // 8
        self.output_W = input_size // 8

    def forward(self, x):
        x = self.dropout(self.pool1(self.relu(self.conv1(x))))
        x = self.dropout(self.pool2(self.relu(self.conv2(x))))
        x = self.dropout(self.pool3(self.relu(self.conv3(x))))
        return self.conv_final(x)
