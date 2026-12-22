"""Label-preserving augmentations for 16x16 shape images.

Every operation is vectorised over the batch. Augmentations destroy
nuisance cues (absolute position, background, exact intensities) while
keeping the block/dot configuration intact, so the encoder is pushed
toward features that describe the configuration itself.
"""
from __future__ import annotations

import numpy as np

from .data import IMAGE_SIZE


def shift_images(imgs: np.ndarray, dys: np.ndarray, dxs: np.ndarray) -> np.ndarray:
    """Translate each image by its own (dy, dx), zero-padding the border."""
    n, s, _ = imgs.shape
    out = np.zeros_like(imgs)
    for dy in range(int(dys.min()), int(dys.max()) + 1):
        for dx in range(int(dxs.min()), int(dxs.max()) + 1):
            idx = np.where((dys == dy) & (dxs == dx))[0]
            if len(idx) == 0:
                continue
            out[idx, max(0, dy):s - max(0, -dy), max(0, dx):s - max(0, -dx)] = \
                imgs[idx, max(0, -dy):s - max(0, dy), max(0, -dx):s - max(0, dx)]
    return out


def augment_batch(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply the full augmentation pipeline to flat images ``x``.

    Pipeline: random shift (+-2 px), intensity scaling, a fresh random
    background overlay, random erasing (50% of images), pixel dropout,
    and Gaussian noise. Input shape and value range [0, 1] are preserved.
    """
    n = len(x)
    s = IMAGE_SIZE
    imgs = x.reshape(n, s, s)
    out = shift_images(imgs, rng.integers(-2, 3, n), rng.integers(-2, 3, n))
    out = out * rng.uniform(0.7, 1.15, (n, 1, 1))
    # Fresh background overlay washes out the render's own background.
    bg = rng.random((n, 4, 4)) * 0.10
    out = out + np.repeat(np.repeat(bg, 4, axis=1), 4, axis=2)
    # Random erasing: one rectangle per image, applied to half the batch.
    h = rng.integers(2, 5, n)
    w = rng.integers(2, 5, n)
    y0 = (rng.random(n) * (s - h + 1)).astype(int)
    x0 = (rng.random(n) * (s - w + 1)).astype(int)
    yy = np.arange(s)[None, :, None]
    xx = np.arange(s)[None, None, :]
    rect = ((yy >= y0[:, None, None]) & (yy < (y0 + h)[:, None, None])
            & (xx >= x0[:, None, None]) & (xx < (x0 + w)[:, None, None]))
    out = np.where(rect & (rng.random(n) < 0.5)[:, None, None], 0.0, out)
    # Pixel dropout + Gaussian noise.
    out = out * (rng.random((n, s, s)) > 0.06) + rng.normal(0.0, 0.10, (n, s, s))
    return np.clip(out, 0.0, 1.0).reshape(n, -1)
