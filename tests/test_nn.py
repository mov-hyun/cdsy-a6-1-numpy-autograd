import unittest

import numpy as np
from numpy.testing import assert_allclose

from core import Tensor
from nn import (Dropout, ELU, LeakyReLU, Linear, ReLU, Sequential, Sigmoid,
                Softmax, Tanh, cross_entropy)
from optim import Adam, SGD


class LayerTests(unittest.TestCase):
    def test_linear_parameters_and_bias_gradient(self):
        layer = Linear(2, 1, init="zero")
        layer.weight.data[:] = [[3], [4]]
        x = Tensor([[1, 2], [2, 1]])
        y = layer(x)
        assert_allclose(y.data, [[11], [10]])
        y.sum().backward()
        assert_allclose(layer.bias.grad, [2])
        assert_allclose(layer.weight.grad, [[3], [3]])

    def test_initial_scale_and_zero_bias(self):
        for name, scale in [("zero", 0), ("random", 1), ("he", .125),
                            ("xavier", (2 / 192)**.5)]:
            with self.subTest(name=name):
                layer = Linear(128, 64, init=name, rng=np.random.default_rng(10))
                assert_allclose(layer.weight.data.std(), scale, rtol=.035)
                assert_allclose(layer.bias.data, 0)
        with self.assertRaises(ValueError):
            Linear(2, 3, init="unknown")

    def test_activation_values_and_derivatives(self):
        for layer, values, gradients in [
            (ReLU(), [0, 1], [0, 1]),
            (Sigmoid(), [.26894142, .73105858], [.19661193, .19661193]),
            (Tanh(), [-.76159416, .76159416], [.41997434, .41997434]),
            (LeakyReLU(), [-.01, 1], [.01, 1]),
            (ELU(), [-.63212056, 1], [.36787944, 1]),
        ]:
            with self.subTest(layer=type(layer).__name__):
                x = Tensor([-1, 1])
                y = layer(x)
                assert_allclose(y.data, values, atol=1e-8)
                y.sum().backward()
                assert_allclose(x.grad, gradients, atol=1e-8)

    def test_softmax_extremes_and_jacobian_product(self):
        x = Tensor([[10000, 10000], [-10000, -10000]])
        y = Softmax()(x)
        assert_allclose(y.data, .5)
        y.backward([[1, 0], [0, 2]])
        assert_allclose(x.grad, [[.25, -.25], [-.5, .5]])
        with np.errstate(over="raise"):
            assert_allclose(Sigmoid()(Tensor([-10000, 10000])).data, [0, 1])
            assert_allclose(ELU()(Tensor([10000])).data, [10000])

    def test_cross_entropy_from_logits_and_invalid_labels(self):
        x = Tensor([[1000, -1000], [0, 0]])
        y = cross_entropy(x, np.array([1, 0]))
        self.assertAlmostEqual(float(y.data), (2000 + np.log(2)) / 2)
        y.backward()
        assert_allclose(x.grad, [[.5, -.5], [-.25, .25]])
        for labels in [[-1, 0], [0, 2], [0.5, 1], [1]]:
            with self.assertRaises(ValueError):
                cross_entropy(x, labels)

    def test_inverted_dropout_train_eval_and_parameters(self):
        chain = Sequential(Dropout(.5, rng=np.random.default_rng(9)))
        x = Tensor(np.ones(128))
        y = chain(x)
        self.assertEqual(set(y.data), {0., 2.})
        y.sum().backward()
        assert_allclose(x.grad, y.data)
        chain.eval()
        assert_allclose(chain(x).data, 1.)
        chain.train()
        self.assertTrue(np.any(chain(x).data == 0))
        self.assertEqual(chain.parameters(), [])


class OptimizerTests(unittest.TestCase):
    def test_sgd_and_coupled_l2(self):
        p = Tensor([2., -4.])
        p.grad = np.array([1., 2.])
        opt = SGD([p], lr=.1, weight_decay=.5)
        opt.step()
        assert_allclose(p.data, [1.8, -4.])
        opt.zero_grad()
        self.assertIsNone(p.grad)
        opt.step()
        assert_allclose(p.data, [1.8, -4.])

    def test_adam_bias_correction_and_direction_change(self):
        p = Tensor([3.])
        opt = Adam([p], lr=.1, betas=(.5, .5), eps=1e-12)
        p.grad = np.array([2.])
        opt.step()
        assert_allclose(p.data, [2.9])
        p.grad = np.array([-1.])
        opt.step()  # m2 = 0이므로 두 번째 갱신량도 0
        assert_allclose(p.data, [2.9])

    def test_adam_l2_affects_zero_data_gradient(self):
        p = Tensor([2.])
        p.grad = np.array([0.])
        Adam([p], lr=.1, weight_decay=.5).step()
        assert_allclose(p.data, [1.9])
