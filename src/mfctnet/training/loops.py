from __future__ import annotations

from typing import Callable, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..evaluation.metrics import macro_accuracy, macro_precision, macro_recall
from .callbacks import EarlyStopper


def _to_device(batch, device):
    return [b.to(device) if torch.is_tensor(b) else b for b in batch]


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    unpack: Callable,
    device: torch.device,
    epoch: int,
    epochs: int,
) -> dict:
    model.train()
    running_loss, preds_all, labels_all = 0.0, [], []
    bar = tqdm(loader, desc=f"Train [{epoch + 1}/{epochs}]", leave=False)
    for batch in bar:
        batch = _to_device(batch, device)
        inputs, labels = unpack(batch)
        optimizer.zero_grad()
        outputs = model(*inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())
        bar.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{macro_accuracy(labels_all, preds_all):.4f}",
        )
    return {
        "loss": running_loss / max(len(loader), 1),
        "accuracy": macro_accuracy(labels_all, preds_all),
        "precision": macro_precision(labels_all, preds_all),
        "recall": macro_recall(labels_all, preds_all),
    }


def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    unpack: Callable,
    device: torch.device,
    epoch: int,
    epochs: int,
) -> dict:
    model.eval()
    running_loss, preds_all, labels_all = 0.0, [], []
    bar = tqdm(loader, desc=f"Valid [{epoch + 1}/{epochs}]", leave=False)
    with torch.no_grad():
        for batch in bar:
            batch = _to_device(batch, device)
            inputs, labels = unpack(batch)
            outputs = model(*inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
    return {
        "loss": running_loss / max(len(loader), 1),
        "accuracy": macro_accuracy(labels_all, preds_all),
        "precision": macro_precision(labels_all, preds_all),
        "recall": macro_recall(labels_all, preds_all),
    }


def _test(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    unpack: Callable,
    device: torch.device,
) -> Tuple[List[int], List[int], dict]:
    model.eval()
    running_loss, preds_all, labels_all = 0.0, [], []
    bar = tqdm(loader, desc="Test", leave=False)
    with torch.no_grad():
        for batch in bar:
            batch = _to_device(batch, device)
            inputs, labels = unpack(batch)
            outputs = model(*inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
    metrics = {
        "loss": running_loss / max(len(loader), 1),
        "accuracy": macro_accuracy(labels_all, preds_all),
        "precision": macro_precision(labels_all, preds_all),
        "recall": macro_recall(labels_all, preds_all),
    }
    return labels_all, preds_all, metrics


def _fit(
    model: nn.Module,
    epochs: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    unpack: Callable,
    device: torch.device,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    early_stopper: EarlyStopper | None = None,
) -> Tuple[List[dict], List[dict]]:
    train_logs, valid_logs = [], []
    for epoch in range(epochs):
        train_metrics = _train_one_epoch(
            model, train_loader, criterion, optimizer, unpack, device, epoch, epochs
        )
        if scheduler is not None:
            scheduler.step()
        val_metrics = _validate(model, val_loader, criterion, unpack, device, epoch, epochs)
        train_logs.append({"Epoch": epoch + 1, **{f"Train {k.capitalize()}": v for k, v in train_metrics.items()}})
        valid_logs.append({"Epoch": epoch + 1, **{f"Val {k.capitalize()}": v for k, v in val_metrics.items()}})
        print(
            f"Epoch {epoch + 1}: "
            f"train loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f}"
        )
        if early_stopper is not None and early_stopper.check_stop(val_metrics["loss"]):
            print(f"early stop @ epoch {epoch + 1}")
            break
    return train_logs, valid_logs


def _unpack_multi(batch):
    *features, labels = batch
    return tuple(features), labels


def _unpack_double(batch):
    f1, f2, labels = batch
    return (f1, f2), labels


def _unpack_single(batch):
    inputs, labels = batch
    return (inputs,), labels


def train_multifeatures(model, epochs, criterion, optimizer, train_loader, val_loader,
                         scheduler=None, early_stopper=None, device=torch.device("cuda")):
    return _fit(model, epochs, train_loader, val_loader, criterion, optimizer, _unpack_multi,
                device, scheduler, early_stopper)


def train_doublefeatures(model, epochs, criterion, optimizer, train_loader, val_loader,
                          scheduler=None, early_stopper=None, device=torch.device("cuda")):
    return _fit(model, epochs, train_loader, val_loader, criterion, optimizer, _unpack_double,
                device, scheduler, early_stopper)


def train_singlefeature(model, epochs, criterion, optimizer, train_loader, val_loader,
                         scheduler=None, early_stopper=None, device=torch.device("cuda")):
    return _fit(model, epochs, train_loader, val_loader, criterion, optimizer, _unpack_single,
                device, scheduler, early_stopper)


def test_multifeatures(model, test_loader, criterion, device):
    return _test(model, test_loader, criterion, _unpack_multi, device)


def test_doublefeatures(model, test_loader, criterion, device):
    return _test(model, test_loader, criterion, _unpack_double, device)


def test_singlefeature(model, test_loader, criterion, device):
    return _test(model, test_loader, criterion, _unpack_single, device)
