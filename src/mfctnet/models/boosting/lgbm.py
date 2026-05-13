from __future__ import annotations

from lightgbm import LGBMClassifier

from .common import BoostingDataset


def train_lgbm(
    dataset: BoostingDataset,
    n_estimators: int = 400,
    max_depth: int = -1,
    learning_rate: float = 0.1,
    random_state: int = 42,
    **kwargs,
) -> LGBMClassifier:
    model = LGBMClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        **kwargs,
    )
    model.fit(dataset.X_train, dataset.y_train, sample_weight=dataset.sample_weights)
    return model
