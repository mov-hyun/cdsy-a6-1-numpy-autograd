import unittest

import numpy as np
from numpy.testing import assert_allclose

from core import Tensor
from gradient_check import check_gradient, run_checks


class GradientTests(unittest.TestCase):
    def test_central_difference_restores_inputs(self):
        x = Tensor([2., -3.])
        r = check_gradient("square", lambda: (x * x).sum(), x)
        self.assertLess(r.relative_error, 1e-7)
        self.assertEqual(r.count, 2)
        assert_allclose(x.data, [2, -3])

    def test_rejects_a_wrong_local_derivative(self):
        x = Tensor([.5, -1.])
        def wrong():
            return Tensor.operation(x.data**2, (x,), lambda g: (g * x.data,)).sum()
        r = check_gradient("broken", wrong, x)
        self.assertGreater(r.relative_error, .3)

    def test_each_layer_passes(self):
        results = run_checks()
        self.assertTrue({"Linear.input", "Linear.weight", "Linear.bias", "ReLU", "Softmax",
                         "Sigmoid", "ELU", "Tanh", "LeakyReLU", "Dropout.train",
                         "Dropout.eval", "Sequential.weight"}.issubset(r.name for r in results))
        for r in results:
            with self.subTest(case=r.name):
                self.assertLess(r.relative_error, 1e-7)
