# Research notes

This project re-implements the core ideas of modern contrastive
representation learning at toy scale, in pure NumPy, so every gradient can
be inspected. The design choices map onto the literature as follows.

## SimCLR and NT-Xent

Chen, Kornblith, Norouzi & Hinton (2020) show that a simple framework —
augment each example twice, encode both views, project them through a
small MLP head, and maximise agreement between views of the same example
while pushing apart views of different examples — learns representations
that transfer well to downstream classification. Two findings from that
paper are built into this repo:

- The loss is NT-Xent, a temperature-scaled softmax over cosine
  similarities in the batch (`src/contrastive/loss.py`).
- Evaluation uses the encoder representation `h`, not the projection
  `z`, because the projection head is trained to discard exactly the
  augmentation-sensitive information that downstream tasks may need.

Reference: Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton,
"A Simple Framework for Contrastive Learning of Visual Representations",
ICML 2020. https://arxiv.org/abs/2002.05709

## InfoNCE

The NT-Xent objective is a form of InfoNCE, introduced by van den Oord,
Li & Vinyals (2018) for Contrastive Predictive Coding: given one positive
sample and a set of negatives, a softmax classifier that picks out the
positive optimises a lower bound on the mutual information between the
two views. In this repo the negatives are simply the other examples in
the batch, as in SimCLR.

Reference: Aaron van den Oord, Yazheng Li, Oriol Vinyals,
"Representation Learning with Contrastive Predictive Coding", 2018.
https://arxiv.org/abs/1807.03748

## Alignment and uniformity

Wang & Isola (2020) decompose the contrastive objective on the unit
hypersphere into two properties: *alignment* (positive pairs should be
close) and *uniformity* (embeddings should spread evenly over the
sphere, preserving information). Both are implemented in
`src/contrastive/metrics.py` and reported before/after training, which
makes it possible to see the two forces trade off as temperature changes:
a lower temperature penalises hard negatives more strongly and tends to
spread embeddings further.

Reference: Tongzhou Wang, Phillip Isola, "Understanding Contrastive
Representation Learning through Alignment and Uniformity on the
Hypersphere", ICML 2020. https://arxiv.org/abs/2005.10242

## Momentum Contrast (context)

He, Fan, Wu, Xie & Girshick (2020) address a limitation this toy project
also feels: in-batch negatives limit the number of negatives to the batch
size. MoCo maintains a queue of past embeddings and a momentum-updated
encoder so the dictionary of negatives can be much larger than the batch.
It is not implemented here — batch size 192 pairs (384 views) is enough
for the synthetic task — but it is the natural next step, and the
temperature sweep in `examples/temperature_sweep.py` shows the same
hard-negative pressure MoCo's larger dictionary provides.

Reference: Kaiming He, Haoqi Fan, Yuxin Wu, Saining Xie, Ross Girshick,
"Momentum Contrast for Unsupervised Visual Representation Learning",
CVPR 2020. https://arxiv.org/abs/1911.05722

## Optimiser

Adam (Kingma & Ba, 2015, "Adam: A Method for Stochastic Optimization",
https://arxiv.org/abs/1412.6980) is implemented from scratch in
`src/contrastive/train.py`, including bias correction.
