"""Downstream evaluation and representation-quality metrics.

kNN and linear-probe accuracy measure how much class structure the frozen
representation ``h`` carries. Alignment and uniformity (Wang & Isola 2020)
measure the geometry of the normalised projections ``z`` directly:

    alignment  = E ||z_i - z_j||^2            over positive pairs (lower is tighter)
    uniformity = log E exp(-2 ||z_i - z_j||^2) over all pairs   (lower is more spread)
"""
from __future__ import annotations

import numpy as np


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def knn_accuracy(h_train: np.ndarray, y_train: np.ndarray,
                 h_test: np.ndarray, y_test: np.ndarray, k: int = 5) -> float:
    """Cosine-similarity kNN classification on frozen embeddings."""
    sims = _normalise(h_test) @ _normalise(h_train).T
    neighbours = np.argsort(-sims, axis=1)[:, :k]
    num_classes = int(max(y_train.max(), y_test.max())) + 1
    votes = np.zeros((len(h_test), num_classes))
    for c in range(num_classes):
        votes[:, c] = np.sum(y_train[neighbours] == c, axis=1)
    return float(np.mean(votes.argmax(axis=1) == y_test))


def linear_probe_accuracy(h_train: np.ndarray, y_train: np.ndarray,
                          h_test: np.ndarray, y_test: np.ndarray,
                          steps: int = 300, lr: float = 0.5,
                          weight_decay: float = 1e-4, seed: int = 0) -> float:
    """Train softmax regression on frozen embeddings; return test accuracy.

    The probe itself is trained from scratch (full-batch gradient descent
    with manual softmax cross-entropy gradients) so the whole project
    stays dependency-free beyond NumPy.
    """
    mu, sd = h_train.mean(axis=0), h_train.std(axis=0) + 1e-8
    a = (h_train - mu) / sd
    b = (h_test - mu) / sd
    num_classes = int(max(y_train.max(), y_test.max())) + 1
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.01, (a.shape[1], num_classes))
    bias = np.zeros(num_classes)
    one_hot = np.eye(num_classes)[y_train]
    for _ in range(steps):
        logits = a @ w + bias
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad = (probs - one_hot) / len(a)
        w -= lr * (a.T @ grad + weight_decay * w)
        bias -= lr * grad.sum(axis=0)
    return float(np.mean((b @ w + bias).argmax(axis=1) == y_test))


def alignment(z1: np.ndarray, z2: np.ndarray) -> float:
    """Mean squared distance between positive-pair projections."""
    return float(np.mean(np.sum((z1 - z2) ** 2, axis=1)))


def uniformity(z: np.ndarray) -> float:
    """Log mean pairwise Gaussian potential of projections on the sphere."""
    sq_dists = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=2)
    mask = ~np.eye(len(z), dtype=bool)
    return float(np.log(np.mean(np.exp(-2.0 * sq_dists[mask]))))
