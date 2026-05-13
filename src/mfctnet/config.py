from dataclasses import dataclass, field
from typing import Dict, Tuple

SUPPORTED_SYMBOLS = ("EURUSD", "GBPUSD", "USDCAD", "USDJPY")
FEATURE_NAMES = ("GASF", "GADF", "RP")
DEFAULT_SEED = 42

OPTIMAL_CLUSTERING_CONDITIONS: Dict[str, Tuple[int, int]] = {
    "EURUSD": (48, 2),
    "GBPUSD": (72, 2),
    "USDCAD": (96, 2),
    "USDJPY": (48, 2),
}


@dataclass
class TrainConfig:
    input_size: int = 48
    num_classes: int = 2
    num_features: int = 3
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-5
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    early_stop_patience: int = 20
    early_stop_min_delta: float = 1e-3


@dataclass
class ClusteringConfig:
    window_sizes: Tuple[int, ...] = (24, 48, 72, 96)
    k_range: Tuple[int, int] = (2, 16)
    metric: str = "dtw"
    max_iter: int = 10
    n_init: int = 1
    random_state: int = 123
    smooth_fraction: float = 0.6
    lowess_iterations: int = 1
    lowess_batch_size: int = 1000


@dataclass
class TBLMConfig:
    horizon: int = 48
    threshold: float = 0.005


@dataclass
class ProjectionConfig:
    cmap: str = "rainbow"
    image_size: int | None = None
    label_map: Dict[int, str] = field(
        default_factory=lambda: {0: "class0", 1: "class1", 2: "class2", 3: "class3"}
    )
