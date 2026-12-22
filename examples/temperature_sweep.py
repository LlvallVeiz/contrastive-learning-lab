"""Small temperature sweep at a reduced training budget (600 steps each).

Temperature controls how sharply NT-Xent penalises hard negatives: too
high and the loss barely distinguishes negatives, too low and training
focuses almost entirely on the single hardest negative.

Run from the repo root:  PYTHONPATH=src python3 examples/temperature_sweep.py
"""
from contrastive import run_experiment


def main() -> None:
    print(f"{'tau':>6}{'final loss':>12}{'kNN':>8}{'probe':>8}"
          f"{'alignment':>11}{'uniformity':>11}")
    for tau in (0.05, 0.1, 0.2, 0.5, 1.0):
        result = run_experiment(steps=600, batch_pairs=128, temperature=tau)
        m = result["after"]
        final_loss = sum(result["losses"][-20:]) / 20
        print(f"{tau:>6.2f}{final_loss:>12.3f}{m['knn']:>8.3f}{m['probe']:>8.3f}"
              f"{m['alignment']:>11.3f}{m['uniformity']:>11.3f}", flush=True)


if __name__ == "__main__":
    main()
