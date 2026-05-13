from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import TrainConfig
from ..training.factory import build_dataloaders, build_model
from ..training.loops import (
    test_doublefeatures,
    test_multifeatures,
    test_singlefeature,
)


_TEST_FN_BY_NUM_FEATURES = {
    3: test_multifeatures,
    2: test_doublefeatures,
    1: test_singlefeature,
}


def evaluate_from_weights(
    model_name: str,
    weight_path: str | Path,
    dataset_path: str,
    num_features: int,
    config: TrainConfig | None = None,
    device: torch.device | None = None,
    feature_names: Tuple[str, str] | None = None,
) -> dict:
    config = config or TrainConfig(num_features=num_features)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, input_size=config.input_size, num_classes=config.num_classes)
    state = torch.load(str(weight_path), map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    _, _, test_loader = build_dataloaders(
        path=dataset_path,
        num_features=num_features,
        config=config,
        feature_names=feature_names,
    )
    criterion = nn.CrossEntropyLoss()
    test_fn = _TEST_FN_BY_NUM_FEATURES[num_features]
    labels, preds, metrics = test_fn(model, test_loader, criterion, device)
    return {"labels": labels, "preds": preds, "metrics": metrics}
