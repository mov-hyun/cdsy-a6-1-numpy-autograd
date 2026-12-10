import unittest

from xor_seeds import compare_seeds, summarize
from train_xor import run_xor


class SeedTests(unittest.TestCase):
    def test_each_seed_is_paired_across_initializers(self):
        rows = compare_seeds([0, 1])
        self.assertEqual([(r["seed"], r["init"]) for r in rows],
                         [(s, k) for s in [0, 1] for k in ["zero", "random", "he"]])
        self.assertEqual(rows[-1]["loss"], run_xor("he", seed=1)[100].loss)

    def test_reports_sample_spread_and_full_accuracy_count(self):
        rows = [{"init": "he", "loss": x, "accuracy": a}
                for x, a in [(1., .75), (2., 1.), (3., 1.)]]
        result = summarize(rows)[0]
        self.assertEqual((result["mean_loss"], result["sample_sd"], result["perfect_count"]),
                         (2., 1., 2))
