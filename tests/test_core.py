import unittest

import numpy as np
from numpy.testing import assert_allclose

from core import Tensor


class TensorTests(unittest.TestCase):
    def test_shared_node_and_repeated_backward(self):
        x = Tensor(3.)
        a = x * x
        y = a + a + x
        y.backward()
        self.assertEqual(x.grad, 13.)
        y.backward()
        self.assertEqual(x.grad, 26.)  # 잎의 기울기만 호출 사이에 누적된다.

    def test_arithmetic_and_broadcast(self):
        a = Tensor([[2.], [4.]])
        b = Tensor([1., 2., 4.])
        y = (a / b + (3 - b) * a - 1).sum()
        y.backward()
        assert_allclose(a.grad, [[3.75], [3.75]])
        assert_allclose(b.grad, [-12., -7.5, -6.375])
        assert_allclose(y.data, 16.5)

    def test_reverse_division_and_sum_axis(self):
        x = Tensor([[1., 2.], [4., 5.]])
        (4 / x).sum(axis=1).backward([1., 2.])
        assert_allclose(x.grad, [[-4., -1.], [-.5, -.32]])

    def test_batched_matmul_and_broadcast_gradient(self):
        a = Tensor([[[1., 2.]], [[3., 4.]]])
        b = Tensor([[2.], [3.]])
        y = a @ b
        assert_allclose(y.data.ravel(), [8., 18.])
        y.sum().backward()
        assert_allclose(a.grad, [[[2., 3.]], [[2., 3.]]])
        assert_allclose(b.grad, [[4.], [6.]])

    def test_vector_matmul_on_either_side(self):
        a, b = Tensor([2., 3.]), Tensor([4., 5.])
        (a @ b).backward()
        assert_allclose(a.grad, [4., 5.])
        assert_allclose(b.grad, [2., 3.])
        m = Tensor([[1., 2.], [3., 4.]])
        (a @ m + m @ b).sum().backward()
        assert_allclose(a.grad, [7., 12.])
        assert_allclose(b.grad, [6., 9.])

    def test_seed_shape_and_constants(self):
        x = Tensor([2., 4.])
        const = Tensor([5., 3.], requires_grad=False)
        result = x * const
        with self.assertRaises(ValueError):
            result.backward()
        with self.assertRaises(ValueError):
            result.backward([1.])
        result.backward([2., 1.])
        assert_allclose(x.grad, [10., 3.])
        self.assertIsNone(const.grad)

    def test_deep_graph_avoids_recursion_limit(self):
        x = Tensor(1.)
        y = x
        for _ in range(2000):
            y = y + 1
        y.backward()
        self.assertEqual(x.grad, 1.)
