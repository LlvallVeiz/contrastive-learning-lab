"""Contrastive learning from first principles (SimCLR-style, NumPy only)."""
from .augment import augment_batch
from .data import CLASS_NAMES, IMAGE_SIZE, make_dataset, render, sample_instances
from .loss import nt_xent
from .metrics import alignment, knn_accuracy, linear_probe_accuracy, uniformity
from .model import EncoderProjector
from .train import Adam, run_experiment, train_contrastive

__all__ = [
    "Adam", "CLASS_NAMES", "EncoderProjector", "IMAGE_SIZE",
    "alignment", "augment_batch", "knn_accuracy", "linear_probe_accuracy",
    "make_dataset", "nt_xent", "render", "run_experiment",
    "sample_instances", "train_contrastive", "uniformity",
]
