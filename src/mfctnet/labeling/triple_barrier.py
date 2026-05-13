from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def triple_barrier_labels(
    close: pd.Series,
    horizon: int,
    threshold: float,
) -> pd.Series:
    future_close = close.shift(-horizon)
    returns = (future_close / close) - 1.0
    labels = pd.Series(np.zeros(len(close), dtype=np.int64), index=close.index)
    labels[returns >= threshold] = 1
    labels[returns <= -threshold] = -1
    labels.loc[returns.isna()] = pd.NA
    return labels


def label_csv_with_tbl(
    input_csv: str | Path,
    output_csv: str | Path,
    horizon: int,
    threshold: float,
    close_column: str = "Close",
) -> Path:
    df = pd.read_csv(input_csv)
    labels = triple_barrier_labels(df[close_column], horizon=horizon, threshold=threshold)
    df["Future_Close"] = df[close_column].shift(-horizon)
    df["Return_N"] = (df["Future_Close"] / df[close_column]) - 1.0
    df["Label"] = labels
    df = df.dropna(subset=["Return_N"]).reset_index(drop=True)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return output_csv
