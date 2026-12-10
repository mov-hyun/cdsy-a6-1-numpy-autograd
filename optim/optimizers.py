"""파라미터를 제자리에서 갱신한다. L2는 손실에 λ||w||²/2를 더한 것과 같다."""
import numpy as np


class SGD:
    def __init__(self, params, lr=.01, weight_decay=0.):
        if lr <= 0 or weight_decay < 0:
            raise ValueError("학습률은 양수, L2 계수는 0 이상이어야 합니다.")
        self.params = list(dict.fromkeys(params))
        self.lr, self.weight_decay = lr, weight_decay

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def _gradients(self):
        for p in self.params:
            if p.grad is not None:
                g = p.grad + self.weight_decay * p.data if self.weight_decay else p.grad
                yield p, g

    def step(self):
        for p, grad in self._gradients():
            p.data -= self.lr * grad


class Adam(SGD):
    """m은 기울기의 이동평균으로 갱신 방향을 정하고, v는 제곱 기울기의 이동평균을 추적한다.
    초기 편향을 보정한 뒤 √v_hat로 나눠 기울기가 큰 좌표의 갱신 폭을 조절한다.
    기본 β=(0.9, 0.999)에서 각 값이 1에 가까울수록 최근 변화에 느리게 반응한다.
    학습률은 전체 갱신 폭을 바꾼다. MNIST에서는 같은 β에서 0.001과 0.002를 검증셋으로 비교했다.
    """
    def __init__(self, params, lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0.):
        super().__init__(params, lr, weight_decay)
        self.b1, self.b2 = betas
        if not (0 <= self.b1 < 1 and 0 <= self.b2 < 1 and eps > 0):
            raise ValueError("betas 또는 eps 범위를 확인하세요.")
        self.eps = eps
        self.state = {}

    def step(self):
        for p, g in self._gradients():
            if p not in self.state:
                self.state[p] = (0, np.zeros_like(g), np.zeros_like(g))
            t, m, v = self.state[p]
            t += 1
            m = self.b1 * m + (1 - self.b1) * g
            v = self.b2 * v + (1 - self.b2) * g*g
            self.state[p] = (t, m, v)
            m_hat, v_hat = m / (1 - self.b1**t), v / (1 - self.b2**t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
