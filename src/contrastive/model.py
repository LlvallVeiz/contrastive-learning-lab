"""MLP encoder + projection head with manual backpropagation.

Architecture (SimCLR-style, Chen et al. 2020):

    x (256) -> Linear -> ReLU -> Linear -> ReLU = h (64, representation)
    h (64)  -> Linear -> ReLU -> Linear = z_raw (32) -> L2-normalise = z

The contrastive loss is applied to the normalised projection ``z``;
downstream evaluation (kNN, linear probe) uses the representation ``h``,
following the SimCLR finding that the projection head discards information
that is useful for downstream tasks.
"""
from __future__ import annotations

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


class EncoderProjector:
    """Two-layer MLP encoder with a two-layer MLP projection head."""

    def __init__(self, input_dim: int = 256, hidden_dim: int = 128,
                 embed_dim: int = 64, proj_hidden_dim: int = 64,
                 proj_dim: int = 32, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)

        def he(fan_in: int, fan_out: int) -> np.ndarray:
            return rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))

        self.params: dict[str, np.ndarray] = {
            "W1": he(input_dim, hidden_dim), "b1": np.zeros(hidden_dim),
            "W2": he(hidden_dim, embed_dim), "b2": np.zeros(embed_dim),
            "W3": he(embed_dim, proj_hidden_dim), "b3": np.zeros(proj_hidden_dim),
            "W4": he(proj_hidden_dim, proj_dim), "b4": np.zeros(proj_dim),
        }
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim

    def forward(self, x: np.ndarray):
        """Return (cache, h, z): representation h and normalised projection z."""
        p = self.params
        a1 = _relu(x @ p["W1"] + p["b1"])
        h = _relu(a1 @ p["W2"] + p["b2"])
        a3 = _relu(h @ p["W3"] + p["b3"])
        z_raw = a3 @ p["W4"] + p["b4"]
        norm = np.linalg.norm(z_raw, axis=1, keepdims=True) + 1e-12
        z = z_raw / norm
        cache = (x, a1, h, a3, z, norm)
        return cache, h, z

    def backward(self, dz: np.ndarray, cache) -> dict[str, np.ndarray]:
        """Gradients of a scalar loss w.r.t. every parameter, given dL/dz."""
        x, a1, h, a3, z, norm = cache
        p = self.params
        grads: dict[str, np.ndarray] = {}
        # Through L2 normalisation: dz_raw = (dz - z * <dz, z>) / ||z_raw||.
        dz_raw = (dz - z * np.sum(dz * z, axis=1, keepdims=True)) / norm
        grads["W4"] = a3.T @ dz_raw
        grads["b4"] = dz_raw.sum(axis=0)
        da3 = (dz_raw @ p["W4"].T) * (a3 > 0)
        grads["W3"] = h.T @ da3
        grads["b3"] = da3.sum(axis=0)
        dh = (da3 @ p["W3"].T) * (h > 0)
        grads["W2"] = a1.T @ dh
        grads["b2"] = dh.sum(axis=0)
        da1 = (dh @ p["W2"].T) * (a1 > 0)
        grads["W1"] = x.T @ da1
        grads["b1"] = da1.sum(axis=0)
        return grads

    def embed(self, x: np.ndarray) -> np.ndarray:
        """Representation h used for downstream evaluation."""
        return self.forward(x)[1]

    def project(self, x: np.ndarray) -> np.ndarray:
        """Normalised projection z used by the contrastive loss."""
        return self.forward(x)[2]
