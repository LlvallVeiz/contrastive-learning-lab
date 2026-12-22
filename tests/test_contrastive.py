"""Unit tests. Run from the repo root:

    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""
import math
import unittest

import numpy as np

from contrastive import (EncoderProjector, alignment, augment_batch,
                         knn_accuracy, make_dataset, nt_xent, render,
                         sample_instances, train_contrastive, uniformity)


class TestNTXent(unittest.TestCase):
    def test_hand_computed_value(self):
        # Two positive pairs of orthogonal unit vectors, tau = 1.
        # Every row: positive similarity 1, two negatives with similarity 0,
        # so each row's loss is -1 + log(e^1 + e^0 + e^0) = log(e + 2) - 1.
        z = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        loss, dz = nt_xent(z, temperature=1.0)
        self.assertAlmostEqual(loss, math.log(math.e + 2.0) - 1.0, places=10)
        self.assertEqual(dz.shape, z.shape)

    def test_lower_temperature_sharpens_loss(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=(16, 8))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        z[8:] = z[:8]  # perfect positive pairs
        loss_hot, _ = nt_xent(z, temperature=1.0)
        loss_cold, _ = nt_xent(z, temperature=0.1)
        self.assertLess(loss_cold, loss_hot)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            nt_xent(np.zeros((5, 4)), temperature=0.1)
        with self.assertRaises(ValueError):
            nt_xent(np.zeros((4, 4)), temperature=0.0)


class TestModel(unittest.TestCase):
    def test_projection_is_unit_norm(self):
        model = EncoderProjector(seed=0)
        x, _ = make_dataset(32, seed=5)
        z = model.project(x)
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-9)
        self.assertEqual(model.embed(x).shape, (32, 64))

    def test_gradient_check_finite_difference(self):
        rng = np.random.default_rng(1)
        model = EncoderProjector(input_dim=8, hidden_dim=6, embed_dim=4,
                                 proj_hidden_dim=5, proj_dim=3, seed=2)
        x = rng.random((6, 8))

        def loss_value():
            return nt_xent(model.project(x), temperature=0.2)[0]

        cache, _h, z = model.forward(x)
        _loss, dz = nt_xent(z, temperature=0.2)
        grads = model.backward(dz, cache)
        eps = 1e-6
        checked = 0
        for name, param in model.params.items():
            for index in [(0,) * param.ndim,
                          tuple(s // 2 for s in param.shape)]:
                original = param[index]
                param[index] = original + eps
                plus = loss_value()
                param[index] = original - eps
                minus = loss_value()
                param[index] = original
                numeric = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(grads[name][index], numeric, delta=1e-5,
                                       msg=f"gradient mismatch in {name}{index}")
                checked += 1
        self.assertEqual(checked, 16)


class TestDataAndAugment(unittest.TestCase):
    def test_dataset_shapes_and_balance(self):
        x, y = make_dataset(400, seed=2)
        self.assertEqual(x.shape, (400, 256))
        self.assertTrue(np.all((x >= 0.0) & (x <= 1.0)))
        counts = np.bincount(y, minlength=4)
        self.assertTrue(np.all(counts == 100))

    def test_two_renders_differ_but_share_label(self):
        instances = sample_instances(16, seed=3)
        rng = np.random.default_rng(4)
        first = render(instances, rng)
        second = render(instances, rng)
        self.assertFalse(np.allclose(first, second))  # nuisance resampled

    def test_augmentation_preserves_shape_and_range(self):
        x, _ = make_dataset(64, seed=6)
        rng = np.random.default_rng(7)
        augmented = augment_batch(x, rng)
        self.assertEqual(augmented.shape, x.shape)
        self.assertTrue(np.all((augmented >= 0.0) & (augmented <= 1.0)))
        self.assertFalse(np.allclose(augmented, x))


class TestMetrics(unittest.TestCase):
    def test_alignment_and_uniformity_extremes(self):
        z = np.eye(4)
        self.assertAlmostEqual(alignment(z, z), 0.0)
        # Orthogonal points: pairwise squared distance 2, so uniformity
        # is log(exp(-4)) = -4. Collapsed points give log(1) = 0.
        self.assertAlmostEqual(uniformity(z), -4.0, places=10)
        collapsed = np.tile(np.array([[1.0, 0.0]]), (8, 1))
        self.assertAlmostEqual(uniformity(collapsed), 0.0, places=10)

    def test_knn_on_separable_embeddings(self):
        rng = np.random.default_rng(8)
        centres = np.eye(4, 8) * 5
        h_train = np.vstack([c + rng.normal(0, 0.1, (25, 8)) for c in centres])
        y_train = np.repeat(np.arange(4), 25)
        h_test = np.vstack([c + rng.normal(0, 0.1, (10, 8)) for c in centres])
        y_test = np.repeat(np.arange(4), 10)
        self.assertEqual(knn_accuracy(h_train, y_train, h_test, y_test), 1.0)


class TestTraining(unittest.TestCase):
    def test_loss_decreases(self):
        instances = sample_instances(512, seed=1)
        model = EncoderProjector(seed=0)
        losses = train_contrastive(model, instances, steps=80, batch_pairs=64,
                                   temperature=0.1, seed=3)
        self.assertLess(np.mean(losses[-10:]), np.mean(losses[:10]))


if __name__ == "__main__":
    unittest.main()
