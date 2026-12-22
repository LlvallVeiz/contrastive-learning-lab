"""Synthetic multi-view shape dataset.

Each *instance* is a latent configuration: a bright 3x3 block with a smaller
2x2 dot placed above, below, left, or right of it. The class label is the
dot direction (4 classes). Rendering an instance adds nuisance variation
that carries no label information: a random low-frequency background,
random distractor dots, and pixel noise. Two renders of the same instance
share the block/dot configuration but differ in nuisance, which is exactly
the multi-view structure contrastive learning exploits (see docs/RESEARCH.md).

Labels are never used during contrastive training; they exist only so the
learned embeddings can be evaluated afterwards.
"""
from __future__ import annotations

import numpy as np

IMAGE_SIZE = 16
NUM_CLASSES = 4
CLASS_NAMES = ["dot-above", "dot-below", "dot-left", "dot-right"]
_DIRECTIONS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])


def sample_instances(n: int, seed: int) -> dict[str, np.ndarray]:
    """Draw ``n`` latent instances (balanced classes, shuffled)."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % NUM_CLASSES
    rng.shuffle(y)
    return {
        "y": y,
        "offset": rng.integers(3, 6, n),          # dot distance from block
        "block_intensity": rng.uniform(0.8, 1.0, n),
        "dot_intensity": rng.uniform(0.8, 1.0, n),
        "cy": rng.integers(5, 11, n),             # block centre row
        "cx": rng.integers(5, 11, n),             # block centre col
    }


def render(instances: dict[str, np.ndarray], rng: np.random.Generator,
           idx: np.ndarray | None = None) -> np.ndarray:
    """Render instances to flat images in [0, 1], shape (n, IMAGE_SIZE**2).

    Nuisance (background, distractors, noise) is resampled on every call,
    so two renders of the same instance form a positive pair.
    """
    keys = ("y", "offset", "block_intensity", "dot_intensity", "cy", "cx")
    y, offset, bi, di, cy, cx = (
        instances[k] if idx is None else instances[k][idx] for k in keys
    )
    n = len(y)
    ar = np.arange(n)
    x = np.zeros((n, IMAGE_SIZE, IMAGE_SIZE))
    # Random low-frequency background (4x4 blocks upscaled), amplitude 0.18.
    bg = rng.random((n, 4, 4)) * 0.18
    x += np.repeat(np.repeat(bg, 4, axis=1), 4, axis=2)
    # Bright 3x3 block at the latent centre.
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            np.add.at(x, (ar, cy + dy, cx + dx), bi)
    # 2x2 dot in the class direction.
    py = np.clip(cy + _DIRECTIONS[y, 0] * offset, 0, IMAGE_SIZE - 2)
    px = np.clip(cx + _DIRECTIONS[y, 1] * offset, 0, IMAGE_SIZE - 2)
    for dy in (0, 1):
        for dx in (0, 1):
            np.add.at(x, (ar, py + dy, px + dx), di)
    # Three random distractor dots (same size as the signal dot).
    for _ in range(3):
        a = rng.integers(0, IMAGE_SIZE - 1, n)
        b = rng.integers(0, IMAGE_SIZE - 1, n)
        val = rng.uniform(0.25, 0.65, n)
        for dy in (0, 1):
            for dx in (0, 1):
                np.add.at(x, (ar, a + dy, b + dx), val)
    x += rng.normal(0.0, 0.06, x.shape)
    return np.clip(x, 0.0, 1.0).reshape(n, -1)


def make_dataset(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One render per instance: returns (X, y) for evaluation."""
    instances = sample_instances(n, seed)
    rng = np.random.default_rng(seed + 1000)
    return render(instances, rng), instances["y"]
