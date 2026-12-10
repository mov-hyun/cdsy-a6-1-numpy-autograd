"""동일 입력의 중앙차분과 역전파를 모든 좌표에서 비교한다."""
from dataclasses import dataclass
from datetime import datetime
import platform
from time import perf_counter

import numpy as np

from core import Tensor
from nn import Dropout, ELU, LeakyReLU, Linear, ReLU, Sequential, Sigmoid, Softmax, Tanh, cross_entropy

EPSILON = 1e-5
TOLERANCE = 1e-7


@dataclass
class Result:
    name: str
    count: int
    index: tuple
    analytic: float
    numerical: float
    max_abs: float
    relative_error: float


def check_gradient(name, objective, parameter, epsilon=EPSILON):
    """objective는 인자 없이 스칼라 Tensor를 돌려주며 호출마다 같은 함수를 계산해야 한다."""
    parameter.grad = None
    objective().backward()
    analytic = parameter.grad.copy()
    numeric = np.zeros_like(parameter.data)
    for i in np.ndindex(parameter.data.shape):
        orig = parameter.data[i]
        try:
            parameter.data[i] = orig + epsilon
            hi = float(objective().data)
            parameter.data[i] = orig - epsilon
            lo = float(objective().data)
        finally:
            parameter.data[i] = orig
        numeric[i] = (hi - lo) / (2 * epsilon)

    # 좌표별 절대 오차도 기록한다. 참값이 0인 좌표에서 상대 오차가 발산하므로
    # 판정에는 레이어(또는 파라미터) 전체 기울기의 대칭 L2 상대 오차를 사용한다.
    delta = np.abs(analytic - numeric)
    denom = max(1e-12, np.linalg.norm(analytic) + np.linalg.norm(numeric))
    relative = np.linalg.norm(delta) / denom
    idx = tuple(map(int, np.unravel_index(np.argmax(delta), delta.shape)))
    return Result(name, numeric.size, idx, float(analytic[idx]), float(numeric[idx]),
                  float(delta[idx]), float(relative) if np.isfinite(relative) else np.inf)


def run_checks():
    x = Tensor([[-1.2, .7, 1.6], [.3, -1.4, .9]])
    weights = np.array([[.8, -.4, 1.3], [-.5, 1.2, .6]])
    results = []

    def check(name, objective, param=x):
        results.append(check_gradient(name, objective, param))

    for layer in (ReLU(), Sigmoid(), Softmax(), Tanh(), LeakyReLU(), ELU()):
        check(type(layer).__name__, lambda: (layer(x) * weights).sum())

    # 수치 미분 양쪽에 같은 마스크를 사용해 난수 차이가 미분값에 섞이지 않게 한다.
    for mode in (True, False):
        def dropout_objective():
            layer = Dropout(.4, rng=np.random.default_rng(42)).train(mode)
            return (layer(x) * weights).sum()
        check("Dropout.train" if mode else "Dropout.eval", dropout_objective)

    linear = Linear(3, 2, rng=np.random.default_rng(42))
    coeff = np.array([[.6, -1.2], [.3, 1.8]])
    def linear_objective():
        return (linear(x) * coeff).sum()
    for key, param in [("input", x), ("weight", linear.weight), ("bias", linear.bias)]:
        check("Linear." + key, linear_objective, param)

    b = Tensor([.5, 1., 2.])
    def arithmetic():
        return (((x + b) * (b - x) / b) * weights).sum()
    check("Arithmetic.input", arithmetic)
    check("Arithmetic.broadcast", arithmetic, b)
    check("CrossEntropy", lambda: cross_entropy(x, [1, 2]))
    model = Sequential(linear, Sigmoid(), Linear(2, 2, rng=np.random.default_rng(7)))
    check("Sequential.weight", lambda: cross_entropy(model(x), [0, 1]), linear.weight)
    return results


def main():
    print(f"Started={datetime.now().astimezone().isoformat(timespec='seconds')} | "
          f"Python={platform.python_version()} NumPy={np.__version__} {platform.system()} {platform.machine()}")
    print("Command: python gradient_check.py")
    print("Deterministic inputs: gradient_check.py (run_checks). Minimal wrong-derivative example: "
          "python -m unittest tests.test_verification.GradientTests.test_rejects_a_wrong_local_derivative")
    start = perf_counter()
    results = run_checks()
    elapsed = perf_counter() - start
    print(f"Central difference epsilon={EPSILON:g} | tensor L2 relative error < {TOLERANCE:g}")
    for r in results:
        status = "PASS" if r.relative_error < TOLERANCE else "FAIL"
        print(f"[{status}] {r.name:20} n={r.count:2} worst={str(r.index):8} "
              f"analytic={r.analytic:+.10e} numerical={r.numerical:+.10e} max_abs={r.max_abs:.3e} rel_L2={r.relative_error:.3e}")
    worst = max(r.relative_error for r in results)
    print(f"Cases={len(results)} coordinates={sum(r.count for r in results)} maximum={worst:.3e}")
    print(f"Gradient checks elapsed: {elapsed:.6f} s (excluding interpreter startup and log output)")
    return int(not worst < TOLERANCE)


if __name__ == "__main__":
    raise SystemExit(main())
