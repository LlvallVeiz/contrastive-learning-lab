"""Contrastive training loop with a from-scratch Adam optimiser."""
from __future__ import annotations

import numpy as np

from .augment import augment_batch
from .data import render, sample_instances
from .loss import nt_xent
from .model import EncoderProjector


class Adam:
    """Adam optimiser (Kingma & Ba 2015) over a dict of parameter arrays."""

    def __init__(self, params: dict[str, np.ndarray], lr: float = 3e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray],
             grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for k in params:
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train_contrastive(model: EncoderProjector, instances: dict[str, np.ndarray],
                      steps: int = 1500, batch_pairs: int = 192,
                      temperature: float = 0.1, lr: float = 3e-3,
                      seed: int = 3) -> list[float]:
    """Train ``model`` in place with NT-Xent; return per-step losses.

    Each step samples ``batch_pairs`` instances, renders two nuisance-
    resampled views of each, augments both views, and takes one Adam step.
    Labels are never touched.
    """
    rng = np.random.default_rng(seed)
    optimiser = Adam(model.params, lr=lr)
    n_instances = len(instances["y"])
    losses: list[float] = []
    for _ in range(steps):
        idx = rng.choice(n_instances, batch_pairs, replace=False)
        view1 = augment_batch(render(instances, rng, idx), rng)
        view2 = augment_batch(render(instances, rng, idx), rng)
        cache, _h, z = model.forward(np.vstack([view1, view2]))
        loss, dz = nt_xent(z, temperature)
        optimiser.step(model.params, model.backward(dz, cache))
        losses.append(loss)
    return losses


def run_experiment(steps: int = 1500, batch_pairs: int = 192,
                   temperature: float = 0.1, lr: float = 3e-3,
                   seed: int = 0) -> dict:
    """Full before/after experiment used by the CLI, examples, and preview.

    Returns a dict with the trained model, loss history, embeddings before
    and after training, labels, and headline metrics. Everything is seeded,
    so repeated runs reproduce identical numbers.
    """
    from .data import make_dataset
    from .metrics import (alignment, knn_accuracy, linear_probe_accuracy,
                          uniformity)

    instances = sample_instances(1600, seed=1)
    x_train, y_train = make_dataset(1600, seed=1)
    x_test, y_test = make_dataset(400, seed=2)

    model = EncoderProjector(seed=seed)
    h_train_before, h_test_before = model.embed(x_train), model.embed(x_test)
    rng = np.random.default_rng(10)
    z1_before = model.project(augment_batch(render(instances, rng, np.arange(256)), rng))
    z2_before = model.project(augment_batch(render(instances, rng, np.arange(256)), rng))

    losses = train_contrastive(model, instances, steps=steps,
                               batch_pairs=batch_pairs,
                               temperature=temperature, lr=lr, seed=3)

    h_train_after, h_test_after = model.embed(x_train), model.embed(x_test)
    rng = np.random.default_rng(10)
    z1_after = model.project(augment_batch(render(instances, rng, np.arange(256)), rng))
    z2_after = model.project(augment_batch(render(instances, rng, np.arange(256)), rng))

    def metrics(h_tr, h_te, z1, z2):
        return {
            "knn": knn_accuracy(h_tr, y_train, h_te, y_test),
            "probe": linear_probe_accuracy(h_tr, y_train, h_te, y_test),
            "alignment": alignment(z1, z2),
            "uniformity": uniformity(np.vstack([z1, z2])),
        }

    return {
        "model": model,
        "losses": losses,
        "y_train": y_train, "y_test": y_test,
        "h_test_before": h_test_before, "h_test_after": h_test_after,
        "before": metrics(h_train_before, h_test_before, z1_before, z2_before),
        "after": metrics(h_train_after, h_test_after, z1_after, z2_after),
        "temperature": temperature, "steps": steps, "batch_pairs": batch_pairs,
    }
