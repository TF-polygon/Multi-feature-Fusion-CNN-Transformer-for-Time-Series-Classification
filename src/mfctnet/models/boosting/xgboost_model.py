from __future__ import annotations

from xgboost import XGBClassifier

from .common import BoostingDataset


def train_xgboost(
    dataset: BoostingDataset,
    n_estimators: int = 400,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    random_state: int = 42,
    **kwargs,
) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        use_label_encoder=False,
        eval_metric="mlogloss",
        **kwargs,
    )
    model.fit(dataset.X_train, dataset.y_train, sample_weight=dataset.sample_weights)
    return model
