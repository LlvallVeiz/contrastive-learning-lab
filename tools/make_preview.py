"""Generate assets/preview.png from a real seeded training run.

Panels: PCA scatter of test embeddings before training, PCA scatter after
training (coloured by the hidden class label), and the NT-Xent loss curve.
Numbers printed by this script are the ones quoted in the README.

Run from the repo root:  PYTHONPATH=src python3 tools/make_preview.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from contrastive import CLASS_NAMES, run_experiment


def pca_2d(h: np.ndarray) -> np.ndarray:
    centred = h - h.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:2].T


def main() -> None:
    result = run_experiment()
    losses = np.array(result["losses"])
    y = result["y_test"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, stage in [(axes[0], "h_test_before", "before"),
                           (axes[1], "h_test_after", "after")]:
        points = pca_2d(result[key])
        for c, name in enumerate(CLASS_NAMES):
            mask = y == c
            ax.scatter(points[mask, 0], points[mask, 1], s=9, alpha=0.75,
                       label=name)
        m = result[stage]
        ax.set_title(f"Embeddings {stage} training\n"
                     f"kNN={m['knn']:.3f}  probe={m['probe']:.3f}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    axes[0].legend(fontsize=7, loc="best")
    window = 25
    smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
    axes[2].plot(losses, color="#bbbbbb", linewidth=0.6, label="per step")
    axes[2].plot(np.arange(window - 1, len(losses)), smoothed,
                 color="#1f77b4", linewidth=1.8, label=f"{window}-step mean")
    axes[2].set_title(f"NT-Xent loss (tau={result['temperature']})\n"
                      f"{np.mean(losses[:20]):.3f} -> {np.mean(losses[-20:]):.3f}")
    axes[2].set_xlabel("training step")
    axes[2].set_ylabel("loss")
    axes[2].legend(fontsize=8)
    fig.suptitle("SimCLR-style contrastive learning from scratch (NumPy only)",
                 fontsize=12)
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "assets" / "preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    print(f"loss {np.mean(losses[:20]):.3f} -> {np.mean(losses[-20:]):.3f}")
    for stage in ("before", "after"):
        m = result[stage]
        print(f"{stage}: kNN={m['knn']:.3f} probe={m['probe']:.3f} "
              f"alignment={m['alignment']:.3f} uniformity={m['uniformity']:.3f}")


if __name__ == "__main__":
    main()
