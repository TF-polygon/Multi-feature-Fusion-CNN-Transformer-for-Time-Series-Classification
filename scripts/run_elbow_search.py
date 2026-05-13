from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mfctnet.clustering import grid_clustering_scores, select_optimal_condition
from mfctnet.config import ClusteringConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="raw price CSV path")
    parser.add_argument("--windows", type=int, nargs="+", default=[24, 48, 72, 96])
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=16)
    parser.add_argument("--column", default="Close")
    parser.add_argument("--output", default="elbow_results.json")
    args = parser.parse_args()

    config = ClusteringConfig(k_range=(args.k_min, args.k_max))
    grid = grid_clustering_scores(args.csv, args.windows, range(args.k_min, args.k_max), config=config, column=args.column)
    window, k, table = select_optimal_condition(grid)
    print(f"optimal condition: window={window}, k={k}")

    payload = {
        "optimal": {"window": window, "k": k},
        "grid": {
            str(w): {
                "k_values": s.k_values.tolist(),
                "wcss": s.wcss.tolist(),
                "silhouette": s.silhouette.tolist(),
                "calinski_harabasz": s.calinski_harabasz.tolist(),
                "davies_bouldin": s.davies_bouldin.tolist(),
            }
            for w, s in grid.items()
        },
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    table.to_csv(Path(args.output).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
