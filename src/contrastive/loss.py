"""NT-Xent (normalised temperature-scaled cross-entropy) loss.

Given 2N normalised projections arranged as [view1_1..view1_N,
view2_1..view2_N], the positive partner of row i is row i+N (or i-N).
For each row the loss is a softmax cross-entropy over cosine similarities
to every other row, scaled by temperature tau:

    l_i = -sim(z_i, z_pos) / tau
          + log sum_{k != i} exp(sim(z_i, z_k) / tau)

and the batch loss is the mean over all 2N rows. This is the InfoNCE
objective (van den Oord et al. 2018) in the form used by SimCLR
(Chen et al. 2020).
"""
from __future__ import annotations

import numpy as np


def nt_xent(z: np.ndarray, temperature: float) -> tuple[float, np.ndarray]:
    """Return (loss, dL/dz) for normalised projections ``z`` of shape (2N, d)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    two_n = len(z)
    if two_n % 2 != 0 or two_n < 4:
        raise ValueError("z must contain an even number of rows >= 4")
    n = two_n // 2
    sim = (z @ z.T) / temperature
    # Exclude self-similarity from the softmax denominator.
    np.fill_diagonal(sim, -1e9)
    row_max = sim.max(axis=1, keepdims=True)
    exp = np.exp(sim - row_max)
    np.fill_diagonal(exp, 0.0)
    denom = exp.sum(axis=1)
    log_sum_exp = row_max[:, 0] + np.log(denom)
    pos = np.concatenate([np.arange(n, two_n), np.arange(n)])
    rows = np.arange(two_n)
    loss = float(np.mean(log_sum_exp - sim[rows, pos]))
    # dL/dsim: softmax probabilities minus the positive one-hot, averaged.
    dsim = exp / denom[:, None]
    dsim[rows, pos] -= 1.0
    dsim /= two_n
    # sim = z z^T / tau  =>  dz = (dsim + dsim^T) z / tau.
    dz = (dsim + dsim.T) @ z / temperature
    return loss, dz
