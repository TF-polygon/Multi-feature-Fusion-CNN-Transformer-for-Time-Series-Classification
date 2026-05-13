from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .elbow import ClusteringScores


def normalize_scores(
    values: np.ndarray,
    maximize: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    vmin, vmax = float(np.min(values)), float(np.max(values))
    spread = max(vmax - vmin, eps)
    normalized = (values - vmin) / spread
    return normalized if maximize else 1.0 - normalized


def composite_score(scores: ClusteringScores) -> np.ndarray:
    sc_norm = normalize_scores(scores.silhouette, maximize=True)
    chi_norm = normalize_scores(scores.calinski_harabasz, maximize=True)
    dbi_norm = normalize_scores(scores.davies_bouldin, maximize=False)
    wcss_norm = normalize_scores(scores.wcss, maximize=False)
    return (sc_norm + chi_norm + dbi_norm + wcss_norm) / 4.0


def select_optimal_condition(
    grid: Dict[int, ClusteringScores],
) -> Tuple[int, int, pd.DataFrame]:
    rows = []
    for window_size, scores in grid.items():
        composite = composite_score(scores)
        for i, k in enumerate(scores.k_values):
            rows.append(
                {
                    "window": int(window_size),
                    "k": int(k),
                    "wcss": float(scores.wcss[i]),
                    "silhouette": float(scores.silhouette[i]),
                    "calinski_harabasz": float(scores.calinski_harabasz[i]),
                    "davies_bouldin": float(scores.davies_bouldin[i]),
                    "composite": float(composite[i]),
                }
            )
    table = pd.DataFrame(rows).sort_values("composite", ascending=False).reset_index(drop=True)
    best = table.iloc[0]
    return int(best["window"]), int(best["k"]), table
