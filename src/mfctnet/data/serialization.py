from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .datasets import DoubleFeatureDataset, MultiFeatureDataset


def _load_rgb_array(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def serialize_multifeature(root_dir: str | Path, output_npz_path: str | Path) -> Path:
    dataset = MultiFeatureDataset(str(root_dir))
    gasf, gadf, rp, labels = [], [], [], []
    for item in tqdm(dataset.data_list, desc="Serialize multi"):
        gasf.append(_load_rgb_array(item["gasf"]))
        gadf.append(_load_rgb_array(item["gadf"]))
        rp.append(_load_rgb_array(item["rp"]))
        labels.append(item["label"])
    output_npz_path = Path(output_npz_path)
    output_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz_path,
        gasf=np.stack(gasf),
        gadf=np.stack(gadf),
        rp=np.stack(rp),
        labels=np.array(labels, dtype=np.int64),
    )
    return output_npz_path


def serialize_doublefeature(
    root_dir: str | Path,
    output_npz_path: str | Path,
    feature1: str,
    feature2: str,
) -> Path:
    dataset = DoubleFeatureDataset(str(root_dir), feature1, feature2)
    f1_arr, f2_arr, labels = [], [], []
    for item in tqdm(dataset.data_list, desc="Serialize double"):
        f1_arr.append(_load_rgb_array(item["f1"]))
        f2_arr.append(_load_rgb_array(item["f2"]))
        labels.append(item["label"])
    output_npz_path = Path(output_npz_path)
    output_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz_path,
        feature1=np.stack(f1_arr),
        feature2=np.stack(f2_arr),
        labels=np.array(labels, dtype=np.int64),
    )
    return output_npz_path
