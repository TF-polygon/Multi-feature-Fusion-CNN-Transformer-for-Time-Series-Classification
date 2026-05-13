from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from tslearn.clustering import TimeSeriesKMeans

from ..config import ClusteringConfig
from ..data.loader import build_window_array, load_price_csv
from ..labeling.cluster_labels import save_clustered_csv


def fit_dtw_kmeans(
    windows: np.ndarray,
    n_clusters: int,
    config: ClusteringConfig | None = None,
) -> TimeSeriesKMeans:
    config = config or ClusteringConfig()
    model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        metric=config.metric,
        max_iter=config.max_iter,
        random_state=config.random_state,
        max_iter_barycenter=config.max_iter,
        n_init=config.n_init,
        verbose=False,
    )
    model.fit(windows)
    return model


def cluster_symbol(
    csv_path: str | Path,
    symbol: str,
    window_size: int,
    n_clusters: int,
    output_dir: str | Path = "clustered_data",
    column: str = "Close",
    config: ClusteringConfig | None = None,
) -> Tuple[TimeSeriesKMeans, np.ndarray, Path]:
    df = load_price_csv(csv_path, column=column)
    windows = build_window_array(df[column].to_numpy(), window_size=window_size, config=config)
    model = fit_dtw_kmeans(windows, n_clusters=n_clusters, config=config)
    out_csv = save_clustered_csv(windows, model.labels_, symbol, n_clusters, output_dir)
    return model, windows, out_csv
