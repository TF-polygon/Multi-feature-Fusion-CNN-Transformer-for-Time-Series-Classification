from __future__ import annotations

import argparse

from mfctnet.labeling import label_csv_with_tbl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--threshold", type=float, default=0.005)
    parser.add_argument("--column", default="Close")
    args = parser.parse_args()

    out = label_csv_with_tbl(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        horizon=args.horizon,
        threshold=args.threshold,
        close_column=args.column,
    )
    print(f"saved TBL-labeled csv: {out}")


if __name__ == "__main__":
    main()
