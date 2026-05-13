from __future__ import annotations

import os
from glob import glob
from typing import Mapping

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _build_class_index(root_dir: str, ref_feature: str = "GASF") -> dict[str, int]:
    base = os.path.join(root_dir, ref_feature)
    if not os.path.isdir(base):
        raise FileNotFoundError(f"reference feature dir not found: {base}")
    classes = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    return {name: idx for idx, name in enumerate(classes)}


class MultiFeatureDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        transform=None,
        class_to_idx: Mapping[str, int] | None = None,
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.class_to_idx = dict(class_to_idx) if class_to_idx else _build_class_index(root_dir)
        self.data_list = self._make_data_list()
        if not self.data_list:
            raise RuntimeError(f"no triplets found under {root_dir}")

    def _make_data_list(self):
        items = []
        for class_name, class_idx in self.class_to_idx.items():
            gasf_dir = os.path.join(self.root_dir, "GASF", class_name)
            for gasf_path in sorted(glob(os.path.join(gasf_dir, "*.png"))):
                fname = os.path.basename(gasf_path)
                gadf_path = os.path.join(self.root_dir, "GADF", class_name, fname)
                rp_path = os.path.join(self.root_dir, "RP", class_name, fname)
                if os.path.exists(gadf_path) and os.path.exists(rp_path):
                    items.append({"gasf": gasf_path, "gadf": gadf_path, "rp": rp_path, "label": class_idx})
        return items

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        item = self.data_list[index]
        gasf = Image.open(item["gasf"]).convert("RGB")
        gadf = Image.open(item["gadf"]).convert("RGB")
        rp = Image.open(item["rp"]).convert("RGB")
        if self.transform:
            gasf, gadf, rp = self.transform(gasf), self.transform(gadf), self.transform(rp)
        return gasf, gadf, rp, torch.tensor(item["label"], dtype=torch.long)


class DoubleFeatureDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        feature1: str,
        feature2: str,
        transform=None,
        class_to_idx: Mapping[str, int] | None = None,
    ):
        self.root_dir = root_dir
        self.f1 = feature1
        self.f2 = feature2
        self.transform = transform
        self.class_to_idx = dict(class_to_idx) if class_to_idx else _build_class_index(root_dir, feature1)
        self.data_list = self._make_data_list()
        if not self.data_list:
            raise RuntimeError(f"no pairs found under {root_dir} for ({feature1}, {feature2})")

    def _make_data_list(self):
        items = []
        for class_name, class_idx in self.class_to_idx.items():
            f1_dir = os.path.join(self.root_dir, self.f1, class_name)
            for f1_path in sorted(glob(os.path.join(f1_dir, "*.png"))):
                fname = os.path.basename(f1_path)
                f2_path = os.path.join(self.root_dir, self.f2, class_name, fname)
                if os.path.exists(f2_path):
                    items.append({"f1": f1_path, "f2": f2_path, "label": class_idx})
        return items

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        item = self.data_list[index]
        img1 = Image.open(item["f1"]).convert("RGB")
        img2 = Image.open(item["f2"]).convert("RGB")
        if self.transform:
            img1, img2 = self.transform(img1), self.transform(img2)
        return img1, img2, torch.tensor(item["label"], dtype=torch.long)


class MultiFeatureNPZDataset(Dataset):
    def __init__(self, npz_path: str, transform=None):
        self.transform = transform
        data = np.load(npz_path)
        self.gasf = data["gasf"]
        self.gadf = data["gadf"]
        self.rp = data["rp"]
        self.labels = data["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        to_pil = transforms.ToPILImage()
        gasf = to_pil(self.gasf[index])
        gadf = to_pil(self.gadf[index])
        rp = to_pil(self.rp[index])
        if self.transform:
            gasf, gadf, rp = self.transform(gasf), self.transform(gadf), self.transform(rp)
        return gasf, gadf, rp, torch.tensor(self.labels[index], dtype=torch.long)


class DoubleFeatureNPZDataset(Dataset):
    def __init__(self, npz_path: str, transform=None):
        self.transform = transform
        data = np.load(npz_path)
        self.f1 = data["feature1"]
        self.f2 = data["feature2"]
        self.labels = data["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        to_pil = transforms.ToPILImage()
        img1 = to_pil(self.f1[index])
        img2 = to_pil(self.f2[index])
        if self.transform:
            img1, img2 = self.transform(img1), self.transform(img2)
        return img1, img2, torch.tensor(self.labels[index], dtype=torch.long)
