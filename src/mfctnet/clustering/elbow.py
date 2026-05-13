from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from tqdm import tqdm

from ..config import ClusteringConfig
from ..data.loader import build_window_array, load_price_csv
from .dtw_kmeans import fit_dtw_kmeans


@dataclass
class ClusteringScores:
    k_values: np.ndarray
    wcss: np.ndarray
    silhouette: np.ndarray
    calinski_harabasz: np.ndarray
    davies_bouldin: np.ndarray


def _flatten_for_metric(windows: np.ndarray) -> np.ndarray:
    return windows.reshape(windows.shape[0], -1)


def evaluate_k(
    windows: np.ndarray,
    k_range: Iterable[int],
    config: ClusteringConfig | None = None,
) -> ClusteringScores:
    k_values, wcss, sc, chi, dbi = [], [], [], [], []
    flat = _flatten_for_metric(windows)
    progress = tqdm(list(k_range), desc="DTW K-means sweep")
    for k in progress:
        model = fit_dtw_kmeans(windows, n_clusters=k, config=config)
        labels = model.labels_
        k_values.append(k)
        wcss.append(model.inertia_)
        sc.append(silhouette_score(flat, labels, metric="euclidean"))
        chi.append(calinski_harabasz_score(flat, labels))
        dbi.append(davies_bouldin_score(flat, labels))
    return ClusteringScores(
        k_values=np.array(k_values),
        wcss=np.array(wcss),
        silhouette=np.array(sc),
        calinski_harabasz=np.array(chi),
        davies_bouldin=np.array(dbi),
    )


def grid_clustering_scores(
    csv_path: str,
    window_sizes: Iterable[int],
    k_range: Iterable[int] | None = None,
    config: ClusteringConfig | None = None,
    column: str = "Close",
) -> Dict[int, ClusteringScores]:
    config = config or ClusteringConfig()
    k_range = list(k_range) if k_range is not None else list(range(*config.k_range))
    df = load_price_csv(csv_path, column=column)
    values = df[column].to_numpy()
    results: Dict[int, ClusteringScores] = {}
    for w in window_sizes:
        windows = build_window_array(values, window_size=w, config=config)
        results[w] = evaluate_k(windows, k_range=k_range, config=config)
    return results
