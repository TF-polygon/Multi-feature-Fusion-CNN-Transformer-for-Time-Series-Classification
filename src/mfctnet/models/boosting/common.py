from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


@dataclass
class BoostingDataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    label_encoder: LabelEncoder
    sample_weights: np.ndarray | None = None


def load_tabular_dataset(
    csv_path: str,
    label_column: str = "Cluster_Label",
    feature_columns: Sequence[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    undersample: bool = False,
    sample_weight: bool = False,
) -> BoostingDataset:
    df = pd.read_csv(csv_path)
    if feature_columns is None:
        feature_columns = [c for c in df.columns if c.startswith("Time_")]
    X = df[list(feature_columns)].to_numpy()
    y = df[label_column].to_numpy()

    if undersample:
        rus = RandomUnderSampler(random_state=random_state)
        X, y = rus.fit_resample(X, y)

    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, stratify=y_enc, random_state=random_state
    )

    weights = None
    if sample_weight:
        from sklearn.utils.class_weight import compute_sample_weight

        weights = compute_sample_weight("balanced", y_train)

    return BoostingDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        label_encoder=encoder,
        sample_weights=weights,
    )


def evaluate_classifier(model, dataset: BoostingDataset) -> dict:
    y_pred = model.predict(dataset.X_test)
    return {
        "accuracy": accuracy_score(dataset.y_test, y_pred),
        "precision": precision_score(dataset.y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(dataset.y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(dataset.y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(dataset.y_test, y_pred),
        "report": classification_report(dataset.y_test, y_pred, zero_division=0),
    }
