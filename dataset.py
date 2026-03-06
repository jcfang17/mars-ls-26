"""Dataset classes for ViT (dual-stream) and CNN (single-stream).

Supports both inference (image_dir based) and training (explicit paths + augmentation).
"""

import glob
import os

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Per-band statistics (nodata excluded)
BAND_MEANS = [124.9178, 12.0142, 899.3688, 125.8956, 116.2160, 90.2304, 87.7363]
BAND_STDS = [38.7925, 10.7325, 3125.3126, 20.7186, 43.9571, 50.5736, 55.8984]
NODATA_THRESH = -1e30

# Bands with per-tile normalization option (slope=1, DEM=2)
PER_TILE_NORM_BANDS = {1, 2}


def _read_and_normalize(img_path, means, stds, per_tile_norm=False):
    """Read 7-band GeoTIFF, handle nodata, normalize. Returns (7, H, W) and validity mask."""
    with rasterio.open(img_path) as src:
        raw = src.read().astype(np.float32)  # (7, 128, 128)

    valid_mask = (raw[1] > NODATA_THRESH).astype(np.float32)

    for b in range(7):
        bad = raw[b] < NODATA_THRESH
        if bad.any():
            raw[b][bad] = means[b]

    for b in range(7):
        if per_tile_norm and b in PER_TILE_NORM_BANDS:
            valid = valid_mask > 0.5
            if valid.any():
                tile_mean = raw[b][valid].mean()
                tile_std = raw[b][valid].std() + 1e-6
            else:
                tile_mean, tile_std = means[b], stds[b]
            raw[b] = (raw[b] - tile_mean) / tile_std
        else:
            raw[b] = (raw[b] - means[b]) / stds[b]

    return raw, valid_mask


def _load_mask(mask_paths, mask_dir, idx, fname):
    """Load mask from explicit paths list or mask directory."""
    if mask_paths is not None:
        mask_path = mask_paths[idx]
    elif mask_dir is not None:
        mask_path = os.path.join(mask_dir, fname)
    else:
        return None
    with rasterio.open(mask_path) as src:
        return src.read(1).astype(np.float32)


def _apply_transform(transform, image_chw, mask=None):
    """Apply augmentation transform. image_chw is (C, H, W) numpy array."""
    image_hwc = image_chw.transpose(1, 2, 0)  # (H, W, C)
    aug = transform(image=image_hwc, mask=mask)
    image_hwc = aug["image"]
    mask = aug.get("mask", mask)
    return image_hwc.transpose(2, 0, 1).copy(), mask


class MarsDualStreamDataset(Dataset):
    """ViT input: CTX (band 4) + auxiliary bands + validity mask."""

    def __init__(self, image_dir, mask_dir=None, img_size=224, transform=None):
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.tif")))
        self.mask_dir = mask_dir
        self._mask_paths = None
        self.img_size = img_size
        self.transform = transform
        self.means = np.array(BAND_MEANS, dtype=np.float32)
        self.stds = np.array(BAND_STDS, dtype=np.float32)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        fname = os.path.basename(img_path)

        raw, valid_mask = _read_and_normalize(img_path, self.means, self.stds)

        # Build 8-channel array: 7 bands + validity mask
        all_bands = np.concatenate([raw, valid_mask[None]], axis=0)  # (8, H, W)

        # Load mask
        mask_paths = getattr(self, '_mask_paths', None)
        mask = _load_mask(mask_paths, self.mask_dir, idx, fname)

        # Apply augmentation at original 128x128 resolution
        transform = getattr(self, 'transform', None)
        if transform is not None:
            all_bands, mask = _apply_transform(transform, all_bands, mask)

        # Split into CTX (band 4 = channel 3) and AUX (rest + validity)
        ctx = all_bands[3:4]  # (1, H, W)
        aux = all_bands[[0, 1, 2, 4, 5, 6, 7]]  # (7, H, W)

        # Resize to img_size
        ctx_tensor = torch.from_numpy(ctx).unsqueeze(0)
        ctx_tensor = F.interpolate(
            ctx_tensor, size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False,
        ).squeeze(0)

        aux_tensor = torch.from_numpy(aux).unsqueeze(0)
        aux_tensor = F.interpolate(
            aux_tensor, size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False,
        ).squeeze(0)

        result = {"ctx": ctx_tensor, "aux": aux_tensor, "filename": fname}
        if mask is not None:
            result["mask"] = torch.from_numpy(mask.copy()).unsqueeze(0)
        return result


class MarsDataset(Dataset):
    """CNN input: all 7 bands + validity mask = 8 channels."""

    def __init__(self, image_dir, mask_dir=None, img_size=224, per_tile_norm=False,
                 transform=None):
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.tif")))
        self.mask_dir = mask_dir
        self._mask_paths = None
        self.img_size = img_size
        self.per_tile_norm = per_tile_norm
        self.transform = transform
        self.means = np.array(BAND_MEANS, dtype=np.float32)
        self.stds = np.array(BAND_STDS, dtype=np.float32)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        fname = os.path.basename(img_path)

        per_tile = getattr(self, 'per_tile_norm', False)
        raw, valid_mask = _read_and_normalize(
            img_path, self.means, self.stds, per_tile_norm=per_tile
        )
        image = np.concatenate([raw, valid_mask[None]], axis=0)  # (8, H, W)

        # Load mask
        mask_paths = getattr(self, '_mask_paths', None)
        mask = _load_mask(mask_paths, self.mask_dir, idx, fname)

        # Apply augmentation at original 128x128 resolution
        transform = getattr(self, 'transform', None)
        if transform is not None:
            image, mask = _apply_transform(transform, image, mask)

        # Resize to img_size
        if self.img_size != 128:
            image_tensor = torch.from_numpy(image).unsqueeze(0)
            image_tensor = F.interpolate(
                image_tensor, size=(self.img_size, self.img_size),
                mode="bilinear", align_corners=False,
            ).squeeze(0)
        else:
            image_tensor = torch.from_numpy(image)

        result = {"image": image_tensor, "filename": fname}
        if mask is not None:
            result["mask"] = torch.from_numpy(mask.copy()).unsqueeze(0)
        return result
