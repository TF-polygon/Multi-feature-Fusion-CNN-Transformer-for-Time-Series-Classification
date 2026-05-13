from __future__ import annotations

import argparse

from mfctnet.config import ProjectionConfig
from mfctnet.features import project_from_clustered_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clustered-csv", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--cmap", default="rainbow")
    parser.add_argument("--image-size", type=int, default=None)
    args = parser.parse_args()

    config = ProjectionConfig(cmap=args.cmap, image_size=args.image_size)
    out = project_from_clustered_csv(args.clustered_csv, args.output_root, config=config)
    print(f"saved projection images under: {out}")


if __name__ == "__main__":
    main()
