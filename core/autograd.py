"""역위상 순서로 계산 그래프를 한 번 순회한다."""
import numpy as np


def sum_to_shape(grad, shape):
    """복제된 축을 합산한다. 예를 들어 (4, 3) → (3,)은 배치 축을 더하고,
    (4, 3) → (4, 1)은 특성 축을 더하되 길이 1인 축을 보존한다.
    (2, 4, 3) → (1, 3)에서는 먼저 앞쪽 길이 2 축, 이어서 길이 4 축을 합산한다.
    """
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def backward(root, seed=None):
    if not root.requires_grad:
        raise ValueError("기울기를 추적하지 않는 텐서입니다.")
    if seed is None:
        if root.data.size != 1:
            raise ValueError("스칼라가 아닌 출력에는 시작 기울기가 필요합니다.")
        seed = np.ones_like(root.data)
    seed = np.asarray(seed, dtype=float)
    if seed.shape != root.data.shape:
        raise ValueError("시작 기울기와 출력의 shape이 다릅니다.")

    order, seen = [], set()
    stack = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            stack.extend((p, False) for p in node._parents if p.requires_grad)

    # 중간 노드는 이번 호출의 기울기만 쓴다. 잎에서는 여러 호출의 결과를 누적한다.
    for node in order:
        if node._parents:
            node.grad = None
    root._accumulate(seed)
    for node in reversed(order):
        if node._parents:
            # 연쇄 법칙으로 상류 기울기를 각 입력에 전파하고, 공유 입력의 경로별 기여를 더한다.
            for parent, contribution in zip(node._parents, node._backward(node.grad)):
                if parent.requires_grad:
                    parent._accumulate(sum_to_shape(contribution, parent.data.shape))
