import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from mnist_data import batches, parse_idx, read_pair
from nn import Linear, Sequential
from optim import SGD
from train_mnist import evaluate, train_epoch


class IdxTests(unittest.TestCase):
    def test_progress_rejects_invalid_batch_size(self):
        model = Sequential(Linear(2, 2, "zero"))
        with self.assertRaises(ValueError):
            train_epoch(model, SGD(model.parameters()), np.zeros((1, 2)), np.array([0]),
                        0, np.random.default_rng(7), history=[])

    def test_progress_covers_every_training_example_without_changing_updates(self):
        x = np.arange(26, dtype=np.uint8).reshape(13, 2)
        y = np.arange(13) % 2
        model = Sequential(Linear(2, 2, "zero"))
        control = Sequential(Linear(2, 2, "zero"))
        history = []
        loss = train_epoch(model, SGD(model.parameters()), x, y, 2, np.random.default_rng(7),
                           history=history)
        reference = train_epoch(control, SGD(control.parameters()), x, y, 2, np.random.default_rng(7))
        self.assertEqual(loss, reference)
        assert_allclose(model.parameters()[0].data, control.parameters()[0].data)
        self.assertEqual([(r["first_batch"], r["last_batch"]) for r in history],
                         [(1, 1), (2, 3), (4, 5), (6, 7)])
        self.assertEqual([r["examples"] for r in history], [2, 4, 4, 3])
        self.assertAlmostEqual(sum(r["examples"] * r["mean_loss"] for r in history) / len(y), loss)

    def test_big_endian_ubyte_images_and_labels(self):
        img = struct.pack(">4I", 2051, 2, 1, 2) + bytes([0, 255, 42, 8])
        lbl = struct.pack(">2I", 2049, 2) + bytes([1, 8])
        with tempfile.TemporaryDirectory() as tmp:
            p, q = Path(tmp) / "images.gz", Path(tmp) / "labels.gz"
            p.write_bytes(gzip.compress(img))
            q.write_bytes(gzip.compress(lbl))
            x, y = read_pair(p, q)
            assert_allclose(x, [[0, 255], [42, 8]])
            assert_allclose(y, [1, 8])
            q.write_bytes(gzip.compress(struct.pack(">2I", 2049, 1) + bytes([0])))
            with self.assertRaises(ValueError):
                read_pair(p, q)

    def test_bad_magic_truncation_and_extra_data(self):
        for raw in [b"", struct.pack(">2I", 2048, 1) + b"x",
                    struct.pack(">2I", 2049, 2) + b"x",
                    struct.pack(">2I", 2049, 1) + b"xy", struct.pack(">2I", 2049, 0)]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_idx(raw)

    def test_batches_cover_tail_exactly_once(self):
        y = np.arange(9)
        x = y.reshape(-1, 1).astype(np.uint8)
        chunks = list(batches(x, y, 4, np.random.default_rng(42)))
        self.assertEqual([len(ys) for _, ys in chunks], [4, 4, 1])
        order = np.concatenate([ys for _, ys in chunks])
        self.assertFalse(np.array_equal(order, y))
        assert_allclose(np.sort(order), y)
        assert_allclose(np.concatenate([xs for xs, _ in chunks]).ravel(), order / 255)
        with self.assertRaises(ValueError):
            list(batches(x, y, 0))

    def test_train_changes_weights_and_evaluation_counts_tail(self):
        model = Sequential(Linear(2, 2, "zero"))
        x = np.array([[255, 0], [0, 255], [255, 0]], dtype=np.uint8)
        y = np.array([0, 1, 0])
        metrics = evaluate(model, x, y, 2)
        self.assertEqual(metrics["correct"], 2)
        self.assertAlmostEqual(metrics["loss"], np.log(2))
        train_epoch(model, SGD(model.parameters(), lr=1.), x[:2], y[:2], 2, np.random.default_rng(0))
        after = evaluate(model, x, y, 2)
        self.assertEqual(after["correct"], 3)
        self.assertLess(after["loss"], metrics["loss"])
