"""CIFAR-10 data pipeline: stratified split, transforms, dataloaders.

Protocol (declared in the report)
---------------------------------
* The 50 000 training images are split **once**, stratified by class, into
  45 000 train / 5 000 validation using a fixed seed. The index file is cached
  on disk so every experiment uses byte-identical splits.
* The 10 000 test images are never touched during model selection.
* Augmentation is applied to the training split only; validation/test receive
  only ToTensor + Normalize.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

CLASS_NAMES: List[str] = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Real per-channel statistics of the CIFAR-10 training set (better than 0.5/0.5/0.5)
MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def build_transforms(cfg: Dict[str, Any], train: bool) -> transforms.Compose:
    """Build the transform pipeline for train or eval.

    The toggles (`augmentation`, `normalize`) are the switches used by the
    ablation study, so "no augmentation" means literally no random ops.

    If ``cfg["resize"]`` is set (e.g. 224 for the pretrained ResNet/ViT
    variants), images are resized first. Training then uses a
    ``RandomResizedCrop`` at that resolution instead of the 32x32
    ``RandomCrop``; validation/test only resize.
    """
    ops: List[Any] = []
    resize = cfg.get("resize", None)
    size = int(resize) if resize else None

    if size:
        ops.append(transforms.Resize(size, antialias=True))

    if train and cfg.get("augmentation", True):
        if size:
            scale = tuple(cfg.get("random_resized_crop_scale", (0.8, 1.0)))
            ops.append(transforms.RandomResizedCrop(size, scale=scale))
        elif cfg.get("random_crop", True):
            ops.append(transforms.RandomCrop(32, padding=4))
        if cfg.get("horizontal_flip", True):
            ops.append(transforms.RandomHorizontalFlip(p=0.5))

    ops.append(transforms.ToTensor())
    if cfg.get("normalize", True):
        mean = tuple(cfg.get("mean", MEAN))
        std = tuple(cfg.get("std", STD))
        ops.append(transforms.Normalize(mean, std))
    return transforms.Compose(ops)


# --------------------------------------------------------------------------- #
# Stratified split
# --------------------------------------------------------------------------- #
def stratified_split(
    targets: List[int], val_frac: float, seed: int, num_classes: int
) -> Tuple[List[int], List[int]]:
    """Per-class shuffle, then take `val_frac` of each class for validation."""
    targets_arr = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train_idx: List[np.ndarray] = []
    val_idx: List[np.ndarray] = []
    for cls in range(num_classes):
        idx = np.flatnonzero(targets_arr == cls)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    train = np.sort(np.concatenate(train_idx))
    val = np.sort(np.concatenate(val_idx))
    return train.tolist(), val.tolist()


def get_or_create_splits(
    root: str,
    targets: List[int],
    val_frac: float,
    seed: int,
    num_classes: int,
) -> Tuple[List[int], List[int], str]:
    """Load the cached split for (seed, val_frac), or compute and cache it."""
    cache = os.path.join(root, f"splits_seed{seed}_val{val_frac:.2f}.json")
    if os.path.exists(cache):
        with open(cache, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload["train"], payload["val"], cache

    train_idx, val_idx = stratified_split(targets, val_frac, seed, num_classes)
    os.makedirs(root, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(
            {"seed": seed, "val_frac": val_frac,
             "train": train_idx, "val": val_idx},
            f,
        )
    return train_idx, val_idx, cache


# --------------------------------------------------------------------------- #
# Datasets & loaders
# --------------------------------------------------------------------------- #
class TransformSubset(Dataset):
    """Index subset with its own transform.

    Deliberately *not* a subclass of `torch.utils.data.Subset`: with batch
    fetching (`__getitems__`) the DataLoader can bypass an overridden
    `__getitem__` on Subset subclasses, which silently returned raw PIL images
    to `default_collate`. A plain `Dataset` keeps the contract unambiguous.
    """

    def __init__(self, dataset: Dataset, indices: Sequence[int], transform) -> None:
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        img, target = self.dataset[self.indices[index]]
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def build_datasets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return train subset, val subset, test set and the split index file path."""
    root = cfg.get("root", "data")
    num_classes = int(cfg.get("num_classes", 10))
    val_frac = float(cfg.get("val_frac", 0.1))
    seed = int(cfg.get("split_seed", cfg.get("seed", 42)))

    # Raw datasets (transform=None) so the same instance serves both pipelines
    raw_train = CIFAR10(root=root, train=True, download=True, transform=None)
    test_raw = CIFAR10(root=root, train=False, download=True, transform=None)

    train_idx, val_idx, split_file = get_or_create_splits(
        root=root,
        targets=raw_train.targets,
        val_frac=val_frac,
        seed=seed,
        num_classes=num_classes,
    )

    eval_tf = build_transforms(cfg, train=False)
    train_set = TransformSubset(raw_train, train_idx, build_transforms(cfg, train=True))
    val_set = TransformSubset(raw_train, val_idx, eval_tf)
    # test gets the eval transform too, but keeps raw pixels reachable separately
    test_set = TransformSubset(test_raw, list(range(len(test_raw))), eval_tf)

    return {
        "train": train_set,
        "val": val_set,
        "test": test_set,
        "test_raw": test_raw,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "split_file": split_file,
        "class_names": list(CLASS_NAMES[:num_classes]),
    }


def build_loaders(
    datasets: Dict[str, Any],
    cfg: Dict[str, Any],
    batch_size: int,
    seed: int,
    pin_memory: Optional[bool] = None,
) -> Dict[str, DataLoader]:
    """`pin_memory=None` means "auto": on for CUDA, off for CPU."""
    num_workers = int(cfg.get("num_workers", 0))
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    pin_memory = bool(pin_memory) and torch.cuda.is_available()
    common = dict(num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        common["persistent_workers"] = True

    return {
        "train": DataLoader(
            datasets["train"], batch_size=batch_size, shuffle=True,
            generator=make_loader_generator(seed), drop_last=False, **common,
        ),
        "val": DataLoader(datasets["val"], batch_size=256, shuffle=False, **common),
        "test": DataLoader(datasets["test"], batch_size=256, shuffle=False, **common),
    }


def make_loader_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def class_distribution(targets: List[int], indices: List[int], num_classes: int = 10) -> List[int]:
    arr = np.asarray(targets)
    return [int((arr[indices] == c).sum()) for c in range(num_classes)]
