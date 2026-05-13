from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from pyts.image import GramianAngularField, RecurrencePlot
from tqdm import tqdm

from ..config import FEATURE_NAMES, ProjectionConfig
from ..labeling.cluster_labels import apply_cluster_labels


def _build_transformers(image_size: int):
    return {
        "GASF": GramianAngularField(method="summation", image_size=image_size),
        "GADF": GramianAngularField(method="difference", image_size=image_size),
        "RP": RecurrencePlot(threshold=None),
    }


def project_window(series: np.ndarray, image_size: int | None = None) -> Dict[str, np.ndarray]:
    arr = np.asarray(series).reshape(1, -1)
    size = image_size or arr.shape[1]
    transformers = _build_transformers(size)
    return {name: tr.fit_transform(arr)[0] for name, tr in transformers.items()}


def project_to_images(X: np.ndarray, image_size: int | None = None) -> Dict[str, np.ndarray]:
    if X.ndim != 2:
        raise ValueError(f"expected (N, T) windows, got shape {X.shape}")
    size = image_size or X.shape[1]
    transformers = _build_transformers(size)
    return {name: tr.fit_transform(X) for name, tr in transformers.items()}


def save_projection_images(
    images: Dict[str, np.ndarray],
    labels: np.ndarray,
    output_root: str | Path,
    label_map: Dict[int, str],
    cmap: str = "rainbow",
    feature_names=FEATURE_NAMES,
) -> Path:
    output_root = Path(output_root)
    for name in feature_names:
        for class_name in label_map.values():
            (output_root / name / class_name).mkdir(parents=True, exist_ok=True)
    for name in feature_names:
        feature_images = images[name]
        for idx, (img, label) in enumerate(
            tqdm(zip(feature_images, labels), total=len(labels), desc=f"Save {name}"),
            start=1,
        ):
            class_name = label_map[int(label)]
            out_path = output_root / name / class_name / f"{class_name.lower()}_{idx}.png"
            plt.imsave(out_path, img, cmap=cmap)
    return output_root


def project_from_clustered_csv(
    clustered_csv: str | Path,
    output_root: str | Path,
    config: ProjectionConfig | None = None,
) -> Path:
    config = config or ProjectionConfig()
    X, y, _ = apply_cluster_labels(clustered_csv, label_map=config.label_map)
    label_map = {idx: name for idx, name in config.label_map.items() if idx in set(int(v) for v in y)}
    images = project_to_images(X, image_size=config.image_size)
    return save_projection_images(images, y, output_root, label_map, cmap=config.cmap)
