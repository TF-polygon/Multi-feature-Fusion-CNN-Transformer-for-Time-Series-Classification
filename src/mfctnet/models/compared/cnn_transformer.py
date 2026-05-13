from __future__ import annotations

import torch
import torch.nn as nn


class CNNTransformer(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        input_size: int = 48,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.cnn_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.proj = nn.Conv2d(64, embed_dim, kernel_size=1)
        feat_size = input_size // 4
        seq_len = feat_size * feat_size
        self.positional_encoding = nn.Parameter(torch.randn(1, seq_len, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.cnn_block(x)
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = x + self.positional_encoding
        x = self.transformer_encoder(x)
        return self.classifier(torch.mean(x, dim=1))


def cnn_transformer(num_classes: int = 2, input_size: int = 48) -> CNNTransformer:
    return CNNTransformer(num_classes=num_classes, input_size=input_size)
