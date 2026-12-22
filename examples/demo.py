"""End-to-end demo: train without labels, then evaluate the embeddings.

Run from the repo root:  PYTHONPATH=src python3 examples/demo.py
"""
import numpy as np

from contrastive import run_experiment


def main() -> None:
    result = run_experiment()
    losses = result["losses"]
    print("Contrastive learning demo (no labels used in training)")
    print(f"NT-Xent loss {np.mean(losses[:20]):.3f} -> "
          f"{np.mean(losses[-20:]):.3f} over {result['steps']} steps")
    for stage in ("before", "after"):
        m = result[stage]
        print(f"{stage:>6}: kNN={m['knn']:.3f}  linear-probe={m['probe']:.3f}  "
              f"alignment={m['alignment']:.3f}  uniformity={m['uniformity']:.3f}")


if __name__ == "__main__":
    main()
