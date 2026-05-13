from __future__ import annotations

import torch
import torch.nn as nn

from .conv_module import ConvBlock


def _transformer_encoder(embed_dim: int, num_heads: int, num_layers: int, dropout: float = 0.1):
    layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=num_heads,
        dim_feedforward=embed_dim * 4,
        dropout=dropout,
        batch_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=num_layers)


class _FusionBackbone(nn.Module):
    def __init__(
        self,
        n_features: int,
        input_size: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
    ):
        super().__init__()
        channels_per_cnn = embed_dim // n_features
        if channels_per_cnn * n_features != embed_dim:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by n_features {n_features}")
        self.cnns = nn.ModuleList(
            [ConvBlock(out_channels=channels_per_cnn, input_size=input_size) for _ in range(n_features)]
        )
        seq_len = self.cnns[0].output_H * self.cnns[0].output_W
        self.transformer = _transformer_encoder(embed_dim, num_heads, num_layers)
        self.positional_embedding = nn.Parameter(torch.randn(1, seq_len, embed_dim))
        self.head = nn.Linear(embed_dim, num_classes)

    def encode(self, inputs):
        feats = [cnn(x) for cnn, x in zip(self.cnns, inputs)]
        x = torch.cat(feats, dim=1)
        x = x.flatten(start_dim=2).transpose(1, 2)
        x = x + self.positional_embedding
        x = self.transformer(x)
        return x.mean(dim=1)


class MFCTNet(_FusionBackbone):
    def __init__(
        self,
        input_size: int = 48,
        embed_dim: int = 384,
        num_heads: int = 8,
        num_layers: int = 3,
        num_classes: int = 2,
    ):
        super().__init__(3, input_size, embed_dim, num_heads, num_layers, num_classes)

    def forward(self, gasf, gadf, rp):
        return self.head(self.encode([gasf, gadf, rp]))


class MFCTNetDoubleFeatures(_FusionBackbone):
    def __init__(
        self,
        input_size: int = 48,
        embed_dim: int = 320,
        num_heads: int = 8,
        num_layers: int = 3,
        num_classes: int = 2,
    ):
        super().__init__(2, input_size, embed_dim, num_heads, num_layers, num_classes)

    def forward(self, f1, f2):
        return self.head(self.encode([f1, f2]))


class MFCTNetSingleFeature(nn.Module):
    def __init__(
        self,
        input_size: int = 48,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 3,
        num_classes: int = 2,
    ):
        super().__init__()
        self.cnn = ConvBlock(out_channels=embed_dim, input_size=input_size)
        seq_len = self.cnn.output_H * self.cnn.output_W
        self.transformer = _transformer_encoder(embed_dim, num_heads, num_layers)
        self.positional_embedding = nn.Parameter(torch.randn(1, seq_len, embed_dim))
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.cnn(x).flatten(start_dim=2).transpose(1, 2)
        x = x + self.positional_embedding
        x = self.transformer(x)
        return self.head(x.mean(dim=1))


def mfct_net(input_size: int = 48, num_classes: int = 2) -> MFCTNet:
    return MFCTNet(input_size=input_size, num_classes=num_classes)


def mfct_net_doublefeatures(input_size: int = 48, num_classes: int = 2) -> MFCTNetDoubleFeatures:
    return MFCTNetDoubleFeatures(input_size=input_size, num_classes=num_classes)


def mfct_net_singlefeature(input_size: int = 48, num_classes: int = 2) -> MFCTNetSingleFeature:
    return MFCTNetSingleFeature(input_size=input_size, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
