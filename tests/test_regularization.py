import unittest

import numpy as np
from numpy.testing import assert_array_equal

from regularization import split_indices, compare


class RegularizationTests(unittest.TestCase):
    def test_split_is_disjoint_and_reproducible(self):
        train, valid = split_indices(100, 10, 20, seed=3)
        self.assertEqual((len(train), len(valid)), (10, 20))
        self.assertFalse(set(train) & set(valid))
        assert_array_equal(valid, split_indices(100, 10, 20, seed=3)[1])
        with self.assertRaises(ValueError):
            split_indices(20, 10, 11, seed=0)

    def test_all_conditions_share_initial_predictions(self):
        rng = np.random.default_rng(4)
        x = rng.integers(0, 256, (16, 784), dtype=np.uint8)
        y = np.arange(16) % 10
        rows = compare(x[:8], y[:8], x[8:], y[8:], epochs=1, seed=3)
        initial = [r for r in rows if r["epoch"] == 0]
        self.assertEqual(len(initial), 4)
        self.assertEqual(len({r["validation_loss"] for r in initial}), 1)
        final = [r for r in rows if r["epoch"] == 1]
        self.assertEqual(len(final), 4)
        self.assertGreater(len({r["validation_loss"] for r in final}), 1)
