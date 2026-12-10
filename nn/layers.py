"""선형층·활성화·정규화 레이어. 마지막 축을 특성(또는 클래스) 축으로 쓴다."""
import numpy as np

from core import Tensor


class Layer:
    training = True

    def parameters(self):
        return []

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)


class Sequential(Layer):
    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return list(dict.fromkeys(p for layer in self.layers for p in layer.parameters()))

    def train(self, mode=True):
        for layer in self.layers:
            layer.train(mode)
        return super().train(mode)


class Linear(Layer):
    def __init__(self, n_in, n_out, init="he", rng=None):
        if n_in < 1 or n_out < 1:
            raise ValueError("입출력 차원은 양수여야 합니다.")
        scales = {"zero": 0., "random": 1., "he": np.sqrt(2 / n_in),
                  "xavier": np.sqrt(2 / (n_in + n_out))}
        if init not in scales:
            raise ValueError(f"지원하지 않는 초기화 방식: {init}")
        rng = np.random.default_rng() if rng is None else rng
        self.weight = Tensor(rng.standard_normal((n_in, n_out)) * scales[init])
        self.bias = Tensor(np.zeros(n_out))

    def __call__(self, x):
        return x @ self.weight + self.bias

    def parameters(self):
        return [self.weight, self.bias]


class ReLU(Layer):
    def __call__(self, x):
        return Tensor.operation(np.maximum(x.data, 0), (x,), lambda g: (g * (x.data > 0),))


class Sigmoid(Layer):
    def __call__(self, x):
        # exp에 음수만 넣으면 큰 음수와 양수 양쪽에서 오버플로를 피한다.
        z = np.exp(-np.abs(x.data))
        y = np.where(x.data >= 0, 1 / (1 + z), z / (1 + z))
        return Tensor.operation(y, (x,), lambda g: (g * y * (1 - y),))


class Softmax(Layer):
    def __call__(self, x):
        z = np.exp(x.data - x.data.max(axis=-1, keepdims=True))
        y = z / z.sum(axis=-1, keepdims=True)
        return Tensor.operation(y, (x,), lambda g: (y * (g - (g*y).sum(-1, keepdims=True)),))


class Tanh(Layer):
    def __call__(self, x):
        y = np.tanh(x.data)
        return Tensor.operation(y, (x,), lambda g: (g * (1 - y*y),))


class LeakyReLU(Layer):
    def __init__(self, slope=.01):
        self.slope = slope

    def __call__(self, x):
        factor = np.where(x.data > 0, 1., self.slope)
        return Tensor.operation(x.data * factor, (x,), lambda g: (g * factor,))


class ELU(Layer):
    def __init__(self, alpha=1.):
        self.alpha = alpha

    def __call__(self, x):
        neg = np.minimum(x.data, 0)
        y = np.where(x.data > 0, x.data, self.alpha * np.expm1(neg))
        slope = np.where(x.data > 0, 1., self.alpha * np.exp(neg))
        return Tensor.operation(y, (x,), lambda g: (g * slope,))


class Dropout(Layer):
    def __init__(self, p=.5, rng=None):
        if not 0 <= p < 1:
            raise ValueError("p는 0 이상 1 미만이어야 합니다.")
        self.p = p
        self.rng = np.random.default_rng() if rng is None else rng

    def __call__(self, x):
        if not self.training or self.p == 0:
            return x
        mask = self.rng.random(x.data.shape) >= self.p
        return x * (mask / (1 - self.p))
