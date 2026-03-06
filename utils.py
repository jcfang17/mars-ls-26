"""Shared utilities for training and evaluation."""

import glob
import math
import os
import random

import numpy as np
import rasterio
import torch

from dataset import MarsDataset, MarsDualStreamDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(preds, masks):
    preds = preds.long().flatten()
    masks = masks.long().flatten()
    tp = ((preds == 1) & (masks == 1)).sum().item()
    fp = ((preds == 1) & (masks == 0)).sum().item()
    fn = ((preds == 0) & (masks == 1)).sum().item()
    tn = ((preds == 0) & (masks == 0)).sum().item()
    iou_fg = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    iou_bg = tn / (tn + fp + fn) if (tn + fp + fn) > 0 else 0.0
    miou = (iou_fg + iou_bg) / 2.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"miou": miou, "iou_fg": iou_fg, "iou_bg": iou_bg,
            "precision": precision, "recall": recall, "f1": f1}


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr_ratio=0.01):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            scale = self.min_lr_ratio + 0.5 * (1 - self.min_lr_ratio) * (
                1 + math.cos(math.pi * progress)
            )
        for pg, blr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = blr * scale


def get_fg_labels(data_root):
    """Get stratification labels and raw fg ratios per image (train+val merged)."""
    dirs = [
        os.path.join(data_root, "train", "masks"),
        os.path.join(data_root, "val", "masks"),
    ]
    labels = []
    ratios = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.tif"))):
            with rasterio.open(f) as src:
                mask = src.read(1)
            fg_ratio = float(mask.mean())
            ratios.append(fg_ratio)
            if fg_ratio < 0.1:
                labels.append(0)
            elif fg_ratio < 0.5:
                labels.append(1)
            else:
                labels.append(2)
    return np.array(labels), np.array(ratios)


def make_cnn_dataset(image_paths, mask_paths, img_size, transform, per_tile_norm=False):
    """Create MarsDataset from explicit file lists."""
    ds = MarsDataset.__new__(MarsDataset)
    ds.image_paths = list(image_paths)
    ds.mask_dir = None
    ds._mask_paths = list(mask_paths)
    ds.img_size = img_size
    ds.transform = transform
    ds.per_tile_norm = per_tile_norm
    ds.means = np.array([124.9178, 12.0142, 899.3688, 125.8956, 116.2160, 90.2304, 87.7363], dtype=np.float32)
    ds.stds = np.array([38.7925, 10.7325, 3125.3126, 20.7186, 43.9571, 50.5736, 55.8984], dtype=np.float32)
    return ds


def make_vit_dataset(image_paths, mask_paths, img_size, transform):
    """Create MarsDualStreamDataset from explicit file lists."""
    ds = MarsDualStreamDataset.__new__(MarsDualStreamDataset)
    ds.image_paths = list(image_paths)
    ds.mask_dir = None
    ds._mask_paths = list(mask_paths)
    ds.img_size = img_size
    ds.transform = transform
    ds.means = np.array([124.9178, 12.0142, 899.3688, 125.8956, 116.2160, 90.2304, 87.7363], dtype=np.float32)
    ds.stds = np.array([38.7925, 10.7325, 3125.3126, 20.7186, 43.9571, 50.5736, 55.8984], dtype=np.float32)
    return ds


def get_train_transform():
    from augment import TrainTransform
    return TrainTransform()


def get_val_transform():
    return None


def collect_paths(data_root):
    """Collect all image and mask paths from train+val directories."""
    train_images = sorted(glob.glob(os.path.join(data_root, "train", "images", "*.tif")))
    val_images = sorted(glob.glob(os.path.join(data_root, "val", "images", "*.tif")))
    all_images = train_images + val_images
    all_masks = []
    for img_path in train_images:
        all_masks.append(os.path.join(data_root, "train", "masks", os.path.basename(img_path)))
    for img_path in val_images:
        all_masks.append(os.path.join(data_root, "val", "masks", os.path.basename(img_path)))
    print(f"Total images: {len(all_images)} (train={len(train_images)}, val={len(val_images)})")
    return all_images, all_masks
