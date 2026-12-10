"""NumPy 배열, 부모 노드 및 국소 역전파 함수를 한 객체로 묶는다."""
import numpy as np

from . import autograd


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = ()
        self._backward = None

    @staticmethod
    def constant(value):
        return value if isinstance(value, Tensor) else Tensor(value, requires_grad=False)

    @classmethod
    def operation(cls, data, parents, backward):
        out = cls(data, requires_grad=any(p.requires_grad for p in parents))
        if out.requires_grad:
            out._parents = parents
            out._backward = backward
        return out

    def _accumulate(self, grad):
        if self.grad is None:
            self.grad = np.array(grad, copy=True)
        else:
            self.grad += grad

    def backward(self, gradient=None):
        autograd.backward(self, gradient)

    def __add__(self, other):
        b = self.constant(other)
        return self.operation(self.data + b.data, (self, b), lambda g: (g, g))

    __radd__ = __add__

    def __neg__(self):
        return self.operation(-self.data, (self,), lambda g: (-g,))

    def __sub__(self, other):
        return self + (-self.constant(other))

    def __rsub__(self, other):
        return self.constant(other) + (-self)

    def __mul__(self, other):
        b = self.constant(other)
        return self.operation(self.data * b.data, (self, b),
                              lambda g: (g * b.data, g * self.data))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = self.constant(other)
        return self.operation(self.data / b.data, (self, b),
                              lambda g: (g / b.data, -g * self.data / b.data**2))

    def __rtruediv__(self, other):
        return self.constant(other) / self

    def __matmul__(self, other):
        b = self.constant(other)
        a_vec, b_vec = self.data.ndim == 1, b.data.ndim == 1
        a2 = self.data[None, :] if a_vec else self.data
        b2 = b.data[:, None] if b_vec else b.data

        def local(g):
            # NumPy matmul이 생략한 행/열 축을 먼저 복원한다.
            if b_vec:
                g = np.expand_dims(g, -1)
            if a_vec:
                g = np.expand_dims(g, -2)
            ga = g @ b2.swapaxes(-1, -2)
            gb = a2.swapaxes(-1, -2) @ g
            return (ga.squeeze(-2) if a_vec else ga,
                    gb.squeeze(-1) if b_vec else gb)

        return self.operation(self.data @ b.data, (self, b), local)

    def __rmatmul__(self, other):
        return self.constant(other) @ self

    def sum(self, axis=None, keepdims=False):
        def local(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis=axis)
            return (np.broadcast_to(g, self.data.shape),)
        return self.operation(self.data.sum(axis=axis, keepdims=keepdims), (self,), local)
