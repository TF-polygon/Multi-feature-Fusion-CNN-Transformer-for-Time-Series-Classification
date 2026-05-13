from __future__ import annotations

import argparse

from mfctnet.models.boosting import (
    evaluate_classifier,
    load_tabular_dataset,
    train_catboost,
    train_lgbm,
    train_xgboost,
)
from mfctnet.utils import set_seed


_TRAINERS = {
    "xgboost": train_xgboost,
    "lgbm": train_lgbm,
    "catboost": train_catboost,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="clustered_<SYMBOL>_<K>cls.csv or TBL csv")
    parser.add_argument("--model", required=True, choices=list(_TRAINERS))
    parser.add_argument("--label-column", default="Cluster_Label")
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--undersample", action="store_true")
    parser.add_argument("--sample-weight", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    dataset = load_tabular_dataset(
        csv_path=args.csv,
        label_column=args.label_column,
        undersample=args.undersample,
        sample_weight=args.sample_weight,
        random_state=args.seed,
    )

    common = {"learning_rate": args.learning_rate, "random_state": args.seed}
    if args.model == "catboost":
        model = train_catboost(dataset, iterations=args.n_estimators, **common)
    else:
        model = _TRAINERS[args.model](dataset, n_estimators=args.n_estimators, **common)

    results = evaluate_classifier(model, dataset)
    print(f"accuracy: {results['accuracy']:.4f}")
    print(f"precision: {results['precision']:.4f}")
    print(f"recall: {results['recall']:.4f}")
    print(f"f1: {results['f1']:.4f}")
    print(results["report"])


if __name__ == "__main__":
    main()
