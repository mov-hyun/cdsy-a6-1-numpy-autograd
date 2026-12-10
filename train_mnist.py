"""정식 MNIST 학습 60,000장으로 한 epoch 학습한 뒤 테스트 10,000장을 평가한다."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np

from core import Tensor
from mnist_data import batches, load_split
from nn import Dropout, Linear, ReLU, Sequential, cross_entropy
from optim import Adam


def make_model(seed=42, dropout=0.):
    rng = np.random.default_rng(seed)
    return Sequential(Linear(784, 128, "he", rng), ReLU(),
                      Dropout(dropout, np.random.default_rng(seed + 2)),
                      Linear(128, 10, "he", rng))


def train_epoch(model, optimizer, x, y, size, rng, history=None):
    if size < 1:
        raise ValueError("배치 크기는 1 이상이어야 합니다.")
    model.train()
    total_loss = 0.
    if history is not None:
        n_batches = (len(y) + size - 1) // size
        ends = {n_batches * k // 4 for k in range(1, 5)}
        first, examples, correct, window_loss = 1, 0, 0, 0.
    for step, (xb, yb) in enumerate(batches(x, y, size, rng), start=1):
        optimizer.zero_grad()
        logits = model(Tensor.constant(xb))
        loss = cross_entropy(logits, yb)
        loss.backward()
        optimizer.step()
        batch_loss = float(loss.data) * len(yb)
        total_loss += batch_loss
        if history is not None:
            # logits와 loss는 현재 배치를 갱신하기 전 순전파에서 얻은 값이다.
            window_loss += batch_loss
            examples += len(yb)
            correct += int(np.count_nonzero(logits.data.argmax(1) == yb))
            if step in ends:
                history.append({"first_batch": first, "last_batch": step, "examples": examples,
                                "mean_loss": window_loss / examples, "accuracy": correct / examples})
                first, examples, correct, window_loss = step + 1, 0, 0, 0.
    return total_loss / len(y)


def evaluate(model, x, y, size=256):
    model.eval()
    correct, total_loss = 0, 0.
    for xb, yb in batches(x, y, size):
        logits = model(Tensor.constant(xb))
        correct += int(np.count_nonzero(logits.data.argmax(1) == yb))
        total_loss += float(cross_entropy(logits, yb).data) * len(yb)
    return {"correct": correct, "count": len(y), "accuracy": correct / len(y),
            "loss": total_loss / len(y)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("reports/mnist.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=.002)
    args = parser.parse_args()
    x, y = load_split(args.data_dir, "train")
    model = make_model(args.seed)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    history = []
    loss = train_epoch(model, optimizer, x, y, args.batch_size, np.random.default_rng(args.seed + 1), history)
    xt, yt = load_split(args.data_dir, "t10k")
    test = evaluate(model, xt, yt)
    target = .95  # 12월 10일 사전평가에서 제시한 1 epoch 테스트 정확도
    report = {"dataset": "MNIST IDX, original train/t10k splits", "python": platform.python_version(),
              "numpy": np.__version__, "seed": args.seed, "epochs": 1, "train_count": len(y),
              "architecture": [784, 128, 10], "batch_size": args.batch_size, "learning_rate": args.learning_rate,
              "optimizer": "Adam", "initialization": "he", "mean_training_loss": loss,
              "training_windows": history, "test": test, "target_accuracy": target,
              "passed": test["accuracy"] >= target}
    encoded = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
