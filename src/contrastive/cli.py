"""Command-line demo: python -m contrastive.cli [--steps N] [--temperature T]"""
from __future__ import annotations

import argparse

import numpy as np

from .train import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-pairs", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    result = run_experiment(steps=args.steps, batch_pairs=args.batch_pairs,
                            temperature=args.temperature, lr=args.lr,
                            seed=args.seed)
    losses = result["losses"]
    print("SimCLR-style contrastive learning from scratch (NumPy only)")
    print(f"temperature={args.temperature}  steps={args.steps}  "
          f"batch_pairs={args.batch_pairs}  seed={args.seed}")
    print(f"NT-Xent loss: {np.mean(losses[:20]):.3f} (first 20 steps) -> "
          f"{np.mean(losses[-20:]):.3f} (last 20 steps)")
    print(f"{'metric':<22}{'before':>10}{'after':>10}")
    for name, key in [("kNN accuracy (k=5)", "knn"),
                      ("linear probe acc.", "probe"),
                      ("alignment (lower=better)", "alignment"),
                      ("uniformity (lower=better)", "uniformity")]:
        print(f"{name:<22}{result['before'][key]:>10.3f}"
              f"{result['after'][key]:>10.3f}")


if __name__ == "__main__":
    main()
