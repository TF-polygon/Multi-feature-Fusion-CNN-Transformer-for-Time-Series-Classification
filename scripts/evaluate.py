from __future__ import annotations

import argparse

from mfctnet.config import TrainConfig
from mfctnet.evaluation import evaluate_from_weights
from mfctnet.training import save_test_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mfct_net")
    parser.add_argument("--weight", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-size", type=int, default=48)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--num-features", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    config = TrainConfig(
        input_size=args.input_size,
        num_classes=args.num_classes,
        num_features=args.num_features,
        batch_size=args.batch_size,
    )

    result = evaluate_from_weights(
        model_name=args.model,
        weight_path=args.weight,
        dataset_path=args.dataset,
        num_features=args.num_features,
        config=config,
    )
    print(f"metrics: {result['metrics']}")
    save_test_results(result["labels"], result["preds"], result["metrics"], args.dataset)


if __name__ == "__main__":
    main()
