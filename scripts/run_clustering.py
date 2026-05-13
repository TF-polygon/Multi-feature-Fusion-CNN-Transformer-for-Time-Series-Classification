from __future__ import annotations

import argparse

from mfctnet.clustering import cluster_symbol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--window-size", type=int, required=True)
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--output-dir", default="clustered_data")
    parser.add_argument("--column", default="Close")
    args = parser.parse_args()

    _, _, out = cluster_symbol(
        csv_path=args.csv,
        symbol=args.symbol,
        window_size=args.window_size,
        n_clusters=args.n_clusters,
        output_dir=args.output_dir,
        column=args.column,
    )
    print(f"saved clustered csv: {out}")


if __name__ == "__main__":
    main()
