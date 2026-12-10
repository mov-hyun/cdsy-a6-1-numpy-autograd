"""분류용 평균 교차 엔트로피. 점수 차이가 커도 log(0)을 계산하지 않는다."""
import numpy as np

from core import Tensor


def cross_entropy(logits, labels):
    scores = logits.data
    labels = np.asarray(labels)
    if (scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]
            or labels.shape != (scores.shape[0],) or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= scores.shape[1])):
        raise ValueError("배치별 유효한 정수 클래스 번호가 필요합니다.")
    n = len(labels)
    rows = np.arange(n)
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    denom = exp.sum(axis=1, keepdims=True)
    loss = (np.log(denom[:, 0]) - shifted[rows, labels]).mean()
    grad = exp / denom
    grad[rows, labels] -= 1
    return Tensor.operation(loss, (logits,), lambda g: (g * grad / n,))
