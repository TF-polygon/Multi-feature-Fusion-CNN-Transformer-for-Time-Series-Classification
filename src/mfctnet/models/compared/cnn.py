from __future__ import annotations

import torch
import torch.nn as nn


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class CNN2D(nn.Module):
    def __init__(self, num_classes: int = 2, input_size: int = 48):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        feat_size = input_size // 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * feat_size * feat_size, 128),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv_block(x)
        return self.classifier(x)


class CNN1D(nn.Module):
    def __init__(self, input_features: int, seq_len: int, num_classes: int = 2):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(input_features, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, input_features, seq_len)
            self.flatten_size = self.conv_block(dummy).numel()
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_size, 256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.conv_block(x))


def cnn2d(num_classes: int = 2, input_size: int = 48) -> CNN2D:
    return CNN2D(num_classes=num_classes, input_size=input_size)


def cnn1d(input_features: int, seq_len: int, num_classes: int = 2) -> CNN1D:
    return CNN1D(input_features=input_features, seq_len=seq_len, num_classes=num_classes)
