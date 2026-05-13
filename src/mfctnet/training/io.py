from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


def _stamp() -> str:
    return datetime.now().strftime("%m-%d_%H-%M")


def save_run_artifacts(
    model: nn.Module,
    train_logs: list[dict],
    valid_logs: list[dict],
    test_results: list[dict] | None = None,
    output_dir: str | Path = ".",
) -> dict:
    output_dir = Path(output_dir)
    weights_dir = output_dir / "weights"
    logs_dir = output_dir / "train_data"
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    weight_path = weights_dir / f"{stamp}.pt"
    torch.save(model.state_dict(), weight_path)
    train_csv = logs_dir / f"{stamp}_train.csv"
    valid_csv = logs_dir / f"{stamp}_valid.csv"
    pd.DataFrame(train_logs).to_csv(train_csv, index=False)
    pd.DataFrame(valid_logs).to_csv(valid_csv, index=False)
    paths = {"weight": weight_path, "train_csv": train_csv, "valid_csv": valid_csv}
    if test_results:
        test_csv = logs_dir / f"{stamp}_test.csv"
        pd.DataFrame(test_results).to_csv(test_csv, index=False)
        paths["test_csv"] = test_csv
    return paths


def save_test_results(
    labels: list[int],
    preds: list[int],
    metrics: dict,
    dataset_path: str,
    output_dir: str | Path = "test_data",
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(dataset_path).stem
    base = output_dir / f"TestResults_{stem}"
    labels_path = base.with_name(base.name + "_labels.npy")
    preds_path = base.with_name(base.name + "_preds.npy")
    metrics_path = base.with_name(base.name + "_perform.txt")
    np.save(labels_path, np.array(labels))
    np.save(preds_path, np.array(preds))
    with open(metrics_path, "w") as f:
        f.write(repr(metrics))
    return {"labels": labels_path, "preds": preds_path, "metrics": metrics_path}
