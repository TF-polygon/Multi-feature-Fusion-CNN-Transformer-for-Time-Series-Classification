from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


class ClusterTimeSeriesDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, channels_first: bool = True):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.channels_first = channels_first

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sequence = self.features[idx]
        sequence = sequence.unsqueeze(0) if self.channels_first else sequence.unsqueeze(-1)
        return sequence, self.labels[idx]


def load_cluster_features(
    clustered_csv: str,
    time_columns: list[str] | None = None,
    label_remap: dict[int, int] | None = None,
    test_size: float = 0.2,
    random_state: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    df = pd.read_csv(clustered_csv)
    if label_remap:
        df["Cluster_Label"] = df["Cluster_Label"].replace(label_remap)
    if time_columns is None:
        time_columns = [c for c in df.columns if c.startswith("Time_")]
    X = df[time_columns].to_numpy(dtype=np.float32)
    y = df["Cluster_Label"].to_numpy(dtype=np.int64)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, scaler
