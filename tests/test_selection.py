import unittest

import numpy as np

from select_mnist import compare_settings, select_best


class SelectionTests(unittest.TestCase):
    def test_ranking_prefers_accuracy_then_lower_loss(self):
        rows = [{"correct": 8, "loss": .1}, {"correct": 9, "loss": .6}, {"correct": 9, "loss": .3}]
        self.assertIs(select_best(rows), rows[2])

    def test_candidates_score_the_same_validation_set(self):
        x = np.random.default_rng(4).integers(0, 256, size=(25, 784), dtype=np.uint8)
        y = np.arange(25) % 10
        candidates = [(4, .001), (2, .002)]
        rows = compare_settings(x[:20], y[:20], x[20:], y[20:], candidates)
        self.assertEqual([(r["batch_size"], r["learning_rate"]) for r in rows], candidates)
        self.assertEqual([r["count"] for r in rows], [5, 5])
        for row in rows:
            self.assertEqual(row["accuracy"], row["correct"] / 5)
