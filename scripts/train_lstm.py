from __future__ import annotations

import argparse

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from mfctnet.evaluation.metrics import classification_summary
from mfctnet.models.compared.lstm import CryptocurrencyLSTM
from mfctnet.models.compared.sequence_dataset import (
    ClusterTimeSeriesDataset,
    load_cluster_features,
)
from mfctnet.utils import set_seed


def _train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="clustered_<SYMBOL>_<K>cls.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remap-negative", action="store_true",
                        help="remap label -1 -> 1 (for TBL-style three-class data)")
    args = parser.parse_args()

    set_seed(args.seed)
    remap = {-1: 1} if args.remap_negative else None
    X_train, X_test, y_train, y_test, _ = load_cluster_features(
        clustered_csv=args.csv,
        label_remap=remap,
        random_state=args.seed,
    )

    train_loader = DataLoader(ClusterTimeSeriesDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(ClusterTimeSeriesDataset(X_test, y_test), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = int(max(y_train.max(), y_test.max())) + 1
    model = CryptocurrencyLSTM(
        input_features=X_train.shape[1],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_classes=num_classes,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        loss, acc = _train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"epoch {epoch + 1}/{args.epochs}: loss={loss:.4f} acc={acc:.4f}")

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for inputs, y in test_loader:
            inputs = inputs.to(device)
            preds.extend(model(inputs).argmax(1).cpu().numpy())
            labels.extend(y.numpy())
    print(classification_summary(labels, preds))


if __name__ == "__main__":
    main()
