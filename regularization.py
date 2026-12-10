"""MNIST 학습 분할 안에서 정규화 유무에 따른 일반화 차이를 측정한다."""
import argparse
import csv
from pathlib import Path

import numpy as np

from mnist_data import load_split
from optim import Adam
from train_mnist import evaluate, make_model, train_epoch


def split_indices(total, train_count, validation_count, seed):
    if min(train_count, validation_count) < 1 or train_count + validation_count > total:
        raise ValueError("분리할 표본 수를 확인하세요.")
    idx = np.random.default_rng(seed).permutation(total)
    return idx[:train_count], idx[train_count:train_count + validation_count]


def compare(x, y, xv, yv, epochs=40, seed=42):
    rows = []
    for name, drop, decay in [("baseline", 0., 0.), ("dropout", .4, 0.),
                              ("l2", 0., .001), ("dropout+l2", .4, .001)]:
        model = make_model(seed, dropout=drop)
        opt = Adam(model.parameters(), lr=.001, weight_decay=decay)
        order = np.random.default_rng(seed + 1)
        for epoch in range(epochs + 1):
            # train loss도 평가 모드로 재측정해 dropout에 따른 측정 조건을 맞춘다.
            if epoch:
                train_epoch(model, opt, x, y, 64, order)
            train = evaluate(model, x, y)
            val = evaluate(model, xv, yv)
            rows.append({"condition": name, "epoch": epoch, "train_loss": train["loss"],
                         "validation_loss": val["loss"], "train_accuracy": train["accuracy"],
                         "validation_accuracy": val["accuracy"],
                         "accuracy_gap": train["accuracy"] - val["accuracy"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("reports/regularization.csv"))
    args = parser.parse_args()
    all_x, all_y = load_split(args.data_dir, "train")
    tr, va = split_indices(len(all_y), 512, 2048, seed=42)
    rows = compare(all_x[tr], all_y[tr], all_x[va], all_y[va])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["epoch"] == 40:
            print(f"{r['condition']:12} train={r['train_accuracy']:.2%} "
                  f"validation={r['validation_accuracy']:.2%} gap={r['accuracy_gap']:.2%} "
                  f"validation_loss={r['validation_loss']:.4f}")


if __name__ == "__main__":
    main()
