from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_clustered_dataframe(window_data: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    if window_data.ndim == 3:
        window_data = np.squeeze(window_data, axis=-1)
    if window_data.shape[0] != labels.shape[0]:
        raise ValueError(
            f"row mismatch: windows={window_data.shape[0]} labels={labels.shape[0]}"
        )
    columns = [f"Time_{i:02d}" for i in range(1, window_data.shape[1] + 1)]
    df = pd.DataFrame(window_data, columns=columns)
    df["Cluster_Label"] = labels
    return df


def save_clustered_csv(
    window_data: np.ndarray,
    labels: np.ndarray,
    symbol: str,
    n_clusters: int,
    output_dir: str | Path = "clustered_data",
) -> Path:
    df = build_clustered_dataframe(window_data, labels)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"clustered_{symbol}_{n_clusters}cls.csv"
    df.to_csv(out, index=False)
    return out


def apply_cluster_labels(
    clustered_csv: str | Path,
    label_map: dict[int, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(clustered_csv)
    y = df["Cluster_Label"].to_numpy()
    X = df.drop(columns=["Cluster_Label"]).to_numpy()
    label_map = label_map or {i: f"class{i}" for i in range(int(y.max()) + 1)}
    names = [label_map[int(v)] for v in y]
    return X, y, names
