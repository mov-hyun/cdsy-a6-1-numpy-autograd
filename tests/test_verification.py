import unittest

import numpy as np
from numpy.testing import assert_allclose

from core import Tensor
from gradient_check import check_gradient, run_checks


class GradientTests(unittest.TestCase):
    def test_coordinate_checker_needs_two_forwards_per_coordinate_plus_reference(self):
        x = Tensor([1., 2., 3.])
        calls = []
        def objective():
            calls.append(x.data.copy())
            return (x*x).sum()
        check_gradient("calls", objective, x)
        self.assertEqual(len(calls), 1 + 2 * x.data.size)
        assert_allclose(calls[0], x.data)
        for i in range(x.data.size):
            delta = np.zeros_like(x.data)
            delta[i] = 1e-5
            assert_allclose(calls[1 + 2*i] - x.data, delta)
            assert_allclose(calls[2 + 2*i] - x.data, -delta)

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
