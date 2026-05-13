from __future__ import annotations

import argparse

from mfctnet.data import serialize_doublefeature, serialize_multifeature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-features", choices=["double", "multi"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--path", required=True, help="output NPZ path")
    parser.add_argument("--f1")
    parser.add_argument("--f2")
    args = parser.parse_args()

    if args.num_features == "multi":
        out = serialize_multifeature(args.dataset, args.path)
    else:
        if not (args.f1 and args.f2):
            parser.error("--f1 and --f2 are required for double serialization")
        out = serialize_doublefeature(args.dataset, args.path, args.f1, args.f2)
    print(f"saved NPZ: {out}")


if __name__ == "__main__":
    main()
