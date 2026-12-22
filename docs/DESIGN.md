# Design

## Goal

Show, end to end and with no ML framework, how contrastive learning turns
unlabelled data into embeddings where class structure is linearly
readable — and make every step (augmentation, encoder, projection head,
NT-Xent, Adam, evaluation) small enough to read in one sitting.

## Dataset: why synthetic shapes

Real image datasets would hide the mechanism behind data loading and
convolutions. Instead each instance is a latent configuration on a 16x16
canvas: a bright 3x3 block plus a 2x2 dot above/below/left/right of it.
The hidden label is the dot direction. Rendering adds label-free nuisance
(random low-frequency background, distractor dots the same size as the
signal dot, pixel noise), and two renders of one instance share only the
configuration. This mirrors the multi-view assumption behind contrastive
learning: views agree on semantics, differ on nuisance.

An earlier design resampled *everything* per view, including the block
position; the instance-matching task was then nearly impossible and the
loss barely moved. Sharing the latent configuration (including centre)
while resampling nuisance is what makes positive pairs matchable without
making pixel similarity a shortcut: before training, kNN on random
embeddings is far from ceiling because background and position dominate
pixel distance.

## Architecture

- Encoder: 256 -> 128 (ReLU) -> 64 (ReLU) = representation `h`.
- Projection head: 64 -> 64 (ReLU) -> 32, L2-normalised = `z`.
- Loss: NT-Xent on `z` with temperature 0.1, batch of 192 positive pairs
  (384 views, so 382 negatives per anchor).
- Optimiser: Adam, lr 3e-3, 1500 steps, all gradients manual
  (finite-difference checked in the tests).
- Augmentations per view: shift +-2 px, intensity scaling, fresh
  background overlay, random erasing, pixel dropout, Gaussian noise.

## Evaluation protocol

Labels are used only after training, on held-out instances:

- **kNN (k=5, cosine)** on frozen `h`: 1600 train embeddings vs 400 test.
- **Linear probe**: softmax regression (trained from scratch) on frozen
  `h`, same split. The probe is retrained from scratch for the
  before/after comparison so the only difference is the representation.
- **Alignment / uniformity** on projections `z` of 256 fresh positive
  pairs (Wang & Isola 2020), computed with the same seeds before/after.

Everything is seeded; `run_experiment()` reproduces identical numbers on
every run, and `tools/make_preview.py` regenerates `assets/preview.png`
from that same run so the figure and the README table cannot drift apart.

## Limitations

- The dataset is synthetic and tiny; the point is the mechanism, not
  benchmark performance. An MLP on raw pixels does not scale to real
  images the way a convolutional encoder would.
- Negatives come only from the current batch (no MoCo-style queue), so
  batch size and temperature interact strongly.
- Same-class instances are treated as negatives (false negatives), which
  is standard for instance discrimination but caps how tightly classes
  can cluster.
- Augmentations are hand-designed for this canvas; on real data the
  augmentation choice is usually the single most important design
  decision, ahead of architecture details.
