from __future__ import annotations

from catboost import CatBoostClassifier

from .common import BoostingDataset


def train_catboost(
    dataset: BoostingDataset,
    iterations: int = 400,
    depth: int = 6,
    learning_rate: float = 0.1,
    random_state: int = 42,
    **kwargs,
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        random_seed=random_state,
        verbose=False,
        **kwargs,
    )
    model.fit(dataset.X_train, dataset.y_train, sample_weight=dataset.sample_weights)
    return model
