"""Pure numpy/scipy augmentations — no albumentations dependency."""

import random
import numpy as np
from scipy.ndimage import gaussian_filter


def d4(image, mask=None, extra_masks=None):
    """Random dihedral transform (D4 group): rotation + optional flip."""
    k = random.randint(0, 3)
    flip = random.random() < 0.5
    image = np.rot90(image, k, axes=(0, 1)).copy()
    if flip:
        image = np.flip(image, axis=1).copy()
    if mask is not None:
        mask = np.rot90(mask, k, axes=(0, 1)).copy()
        if flip:
            mask = np.flip(mask, axis=1).copy()
    if extra_masks is not None:
        extra_masks = [np.rot90(m, k, axes=(0, 1)).copy() for m in extra_masks]
        if flip:
            extra_masks = [np.flip(m, axis=1).copy() for m in extra_masks]
    return image, mask, extra_masks


def shift_scale_rotate(image, mask=None, extra_masks=None,
                       shift_limit=0.1, scale_limit=0.15, rotate_limit=30,
                       p=0.5):
    """Random affine: shift, scale, rotate with constant border (0)."""
    if random.random() > p:
        return image, mask, extra_masks

    from scipy.ndimage import affine_transform

    h, w = image.shape[:2]
    angle = random.uniform(-rotate_limit, rotate_limit) * np.pi / 180.0
    scale = 1.0 + random.uniform(-scale_limit, scale_limit)
    dx = random.uniform(-shift_limit, shift_limit) * w
    dy = random.uniform(-shift_limit, shift_limit) * h

    cos_a, sin_a = np.cos(angle), np.sin(angle)
    # Rotation + scale matrix (inverse for affine_transform)
    mat = np.array([[cos_a, sin_a], [-sin_a, cos_a]]) / scale
    cx, cy = w / 2.0, h / 2.0
    offset = np.array([cy - mat[0, 0] * cy - mat[0, 1] * cx - dy,
                        cx - mat[1, 0] * cy - mat[1, 1] * cx - dx])

    # Apply to each channel
    out_image = np.zeros_like(image)
    for c in range(image.shape[2]):
        out_image[:, :, c] = affine_transform(image[:, :, c], mat, offset=offset,
                                               order=1, mode='constant', cval=0.0)
    if mask is not None:
        mask = affine_transform(mask, mat, offset=offset, order=0,
                                mode='constant', cval=0.0)
    if extra_masks is not None:
        extra_masks = [affine_transform(m, mat, offset=offset, order=0,
                                        mode='constant', cval=0.0)
                       for m in extra_masks]
    return out_image, mask, extra_masks


def gauss_noise(image, var_limit=(0.001, 0.005), p=0.2):
    """Add Gaussian noise."""
    if random.random() > p:
        return image
    var = random.uniform(*var_limit)
    noise = np.random.normal(0, np.sqrt(var), image.shape).astype(np.float32)
    return image + noise


def gauss_blur(image, blur_limit=(3, 5), p=0.2):
    """Apply Gaussian blur."""
    if random.random() > p:
        return image
    # sigma ~ kernel_size / 6
    ksize = random.choice(range(blur_limit[0], blur_limit[1] + 1, 2))
    sigma = ksize / 6.0
    out = np.zeros_like(image)
    for c in range(image.shape[2]):
        out[:, :, c] = gaussian_filter(image[:, :, c], sigma=sigma)
    return out


def brightness_contrast(image, brightness_limit=0.1, contrast_limit=0.1, p=0.3):
    """Random brightness and contrast adjustment."""
    if random.random() > p:
        return image
    alpha = 1.0 + random.uniform(-contrast_limit, contrast_limit)
    beta = random.uniform(-brightness_limit, brightness_limit)
    return image * alpha + beta


class TrainTransform:
    """Training augmentation pipeline (replaces albumentations)."""

    def __call__(self, image, mask=None, extra_masks=None):
        """Apply augmentations.

        Args:
            image: (H, W, C) numpy float32 array
            mask: (H, W) numpy float32 array or None
            extra_masks: list of (H, W) numpy arrays or None

        Returns:
            dict with 'image', optionally 'mask' and 'extra_masks'
        """
        # Geometric (applied to image + all masks jointly)
        image, mask, extra_masks = d4(image, mask, extra_masks)
        image, mask, extra_masks = shift_scale_rotate(image, mask, extra_masks)

        # Pixel-level (image only)
        image = gauss_noise(image)
        image = gauss_blur(image)
        image = brightness_contrast(image)

        result = {"image": image}
        if mask is not None:
            result["mask"] = mask
        if extra_masks is not None:
            result["extra_masks"] = extra_masks
        return result
