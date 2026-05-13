from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tslearn.preprocessing import TimeSeriesScalerMinMax
from tsmoothie.smoother import LowessSmoother, WindowWrapper

from ..config import ClusteringConfig


def load_price_csv(
    path: str | Path,
    column: str = "Close",
    interpolate: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    if column not in df.columns:
        raise KeyError(f"column '{column}' not found in {path}")
    if interpolate:
        df[column] = df[column].interpolate(method="linear", limit_direction="both")
    return df


def smooth_series(
    values: np.ndarray,
    window_size: int,
    config: ClusteringConfig | None = None,
) -> WindowWrapper:
    config = config or ClusteringConfig()
    smoother = WindowWrapper(
        LowessSmoother(
            smooth_fraction=config.smooth_fraction,
            iterations=config.lowess_iterations,
            batch_size=config.lowess_batch_size,
        ),
        window_shape=window_size,
    )
    smoother.smooth(np.asarray(values, dtype=float))
    return smoother


def build_window_array(
    series: np.ndarray,
    window_size: int,
    config: ClusteringConfig | None = None,
    scale_minmax: bool = True,
) -> np.ndarray:
    smoother = smooth_series(series, window_size, config)
    windows = smoother.Smoother.data
    if scale_minmax:
        windows = TimeSeriesScalerMinMax().fit_transform(windows)
    return windows


def iter_currency_files(
    raw_dir: str | Path,
    symbols: Iterable[str],
    suffix: str = "1h_raw.csv",
) -> dict[str, Path]:
    raw_dir = Path(raw_dir)
    return {sym: raw_dir / f"{sym.lower()}{suffix}" for sym in symbols}
