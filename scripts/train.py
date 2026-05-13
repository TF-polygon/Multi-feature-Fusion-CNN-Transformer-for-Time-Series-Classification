from __future__ import annotations

import argparse

import torch

from mfctnet.config import TrainConfig
from mfctnet.training import (
    EarlyStopper,
    build_criterion,
    build_dataloaders,
    build_model,
    build_optimizer,
    save_run_artifacts,
    save_test_results,
    test_doublefeatures,
    test_multifeatures,
    test_singlefeature,
    train_doublefeatures,
    train_multifeatures,
    train_singlefeature,
)
from mfctnet.utils import set_seed


_TRAIN_FN = {
    "mfct_net": train_multifeatures,
    "mfct_net_doublefeatures": train_doublefeatures,
    "mfct_net_singlefeature": train_singlefeature,
}

_TEST_FN = {
    "mfct_net": test_multifeatures,
    "mfct_net_doublefeatures": test_doublefeatures,
    "mfct_net_singlefeature": test_singlefeature,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mfct_net", choices=list(_TRAIN_FN))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-size", type=int, default=48)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--num-features", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    set_seed(args.seed)
    config = TrainConfig(
        input_size=args.input_size,
        num_classes=args.num_classes,
        num_features=args.num_features,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, config.input_size, config.num_classes).to(device)
    criterion = build_criterion()
    optimizer = build_optimizer(model, config)

    train_loader, val_loader, test_loader = build_dataloaders(
        path=args.dataset,
        num_features=config.num_features,
        config=config,
        seed=args.seed,
    )

    stopper = EarlyStopper(config.early_stop_patience, config.early_stop_min_delta) if args.early_stopping else None
    train_fn = _TRAIN_FN[args.model]
    train_logs, valid_logs = train_fn(
        model=model,
        epochs=config.epochs,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        early_stopper=stopper,
        device=device,
    )

    test_fn = _TEST_FN[args.model]
    labels, preds, metrics = test_fn(model, test_loader, criterion, device)
    print(f"test metrics: {metrics}")

    save_run_artifacts(model, train_logs, valid_logs, [metrics], output_dir=args.output_dir)
    save_test_results(labels, preds, metrics, args.dataset)


if __name__ == "__main__":
    main()
