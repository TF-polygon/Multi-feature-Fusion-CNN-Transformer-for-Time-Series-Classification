from __future__ import annotations

from typing import Tuple

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from ..config import TrainConfig
from ..data.datasets import (
    DoubleFeatureDataset,
    DoubleFeatureNPZDataset,
    MultiFeatureDataset,
    MultiFeatureNPZDataset,
)
from ..models import mfct_net, mfct_net_doublefeatures, mfct_net_singlefeature


_MODEL_REGISTRY = {
    "mfct_net": mfct_net,
    "mfct_net_doublefeatures": mfct_net_doublefeatures,
    "mfct_net_singlefeature": mfct_net_singlefeature,
}


def build_model(name: str, input_size: int, num_classes: int = 2) -> nn.Module:
    if name not in _MODEL_REGISTRY:
        raise KeyError(f"unknown model '{name}'. choices: {list(_MODEL_REGISTRY)}")
    return _MODEL_REGISTRY[name](input_size=input_size, num_classes=num_classes)


def build_optimizer(model: nn.Module, config: TrainConfig) -> optim.Optimizer:
    return optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)


def build_criterion() -> nn.Module:
    return nn.CrossEntropyLoss()


def _default_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.RandomErasing(),
        ]
    )


def _select_dataset(num_features: int, path: str, transform, feature_names: Tuple[str, str] | None):
    if num_features == 3:
        if path.endswith(".npz"):
            return MultiFeatureNPZDataset(path, transform=transform)
        return MultiFeatureDataset(path, transform=transform)
    if num_features == 2:
        if path.endswith(".npz"):
            return DoubleFeatureNPZDataset(path, transform=transform)
        if feature_names is None:
            raise ValueError("feature_names is required for non-NPZ DoubleFeatureDataset")
        return DoubleFeatureDataset(path, feature_names[0], feature_names[1], transform=transform)
    return datasets.ImageFolder(path, transform=transform)


def build_dataloaders(
    path: str,
    num_features: int,
    config: TrainConfig,
    transform=None,
    feature_names: Tuple[str, str] | None = None,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    transform = transform or _default_transform()
    dataset = _select_dataset(num_features, path, transform, feature_names)
    total = len(dataset)
    train_size = int(total * config.train_ratio)
    val_size = int(total * config.val_ratio)
    test_size = total - train_size - val_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
