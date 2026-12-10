import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_xor import run_xor, write_artifacts


class XorTests(unittest.TestCase):
    def test_snapshots_capture_real_weights_and_hidden_outputs_without_changing_curve(self):
        for init in ("zero", "he"):
            snapshots = []
            curve = run_xor(init, epochs=50, snapshots=snapshots)
            self.assertEqual(curve, run_xor(init, epochs=50))
            self.assertEqual([s["epoch"] for s in snapshots], [0, 50])
            for s in snapshots:
                hidden = np.array(s["hidden_outputs"])
                weights = np.array(s["hidden_weights"])
                self.assertEqual(hidden.shape, (4, 16))
                self.assertEqual(weights.shape, (2, 16))
                self.assertEqual(np.array(s["output_weights"]).shape, (16, 2))
                self.assertEqual(np.any(hidden), init == "he")
                self.assertEqual(np.any(weights), init == "he")
                self.assertEqual(np.any(s["output_weights"]), init == "he")
                self.assertEqual(s["loss"], curve[s["epoch"]].loss)

    def test_zero_stalls_and_he_learns(self):
        zero = run_xor("zero")
        self.assertEqual(len(zero), 101)
        self.assertAlmostEqual(zero[0].loss, 0.6931471805599453)
        self.assertAlmostEqual(zero[50].loss, zero[0].loss)
        self.assertEqual(zero[50].accuracy, .5)
        he = run_xor("he")
        self.assertTrue(he[-1].loss < .1 or he[-1].accuracy >= .95)

    def test_seed_is_reproducible(self):
        self.assertEqual(run_xor("random", epochs=5), run_xor("random", epochs=5))

    def test_artifacts_include_raw_curves_and_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            curves = {k: run_xor(k, epochs=2) for k in ("zero", "random", "he")}
            write_artifacts(curves, root)
            with (root / "reports/xor_history.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9)
            self.assertEqual({r["init"] for r in rows}, set(curves))
            self.assertEqual((root / "figures/xor_initialization.png").read_bytes()[:8],
                             b"\x89PNG\r\n\x1a\n")
