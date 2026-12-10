"""공식 학습 분할 안에서 1 epoch의 배치 크기와 Adam 학습률을 비교한다."""
import argparse
import json
from pathlib import Path

import numpy as np

from mnist_data import load_split, split_indices
from optim import Adam
from train_mnist import evaluate, make_model, train_epoch


CANDIDATES = [(b, lr) for b in (128, 64, 32) for lr in (.001, .002)]
SPLIT_SEED = 136002


def compare_settings(x, y, xv, yv, candidates=CANDIDATES, seed=42):
    rows = []
    for size, lr in candidates:
        model = make_model(seed)
        optimizer = Adam(model.parameters(), lr=lr)
        # 각 후보는 같은 가중치에서 시작해 같은 순서로 학습 표본을 한 번만 본다.
        train_epoch(model, optimizer, x, y, size, np.random.default_rng(seed + 1))
        rows.append({"batch_size": size, "learning_rate": lr, **evaluate(model, xv, yv)})
    return rows


def select_best(rows):
    """같은 검증 표본에서 정답 수가 최대인 후보를 고른다. 동률이면 손실이 낮은 후보를 쓴다."""
    return max(rows, key=lambda row: (row["correct"], -row["loss"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("reports/mnist_validation.json"))
    args = parser.parse_args()
    x, y = load_split(args.data_dir, "train")
    tr, va = split_indices(len(y), 54000, 6000, seed=SPLIT_SEED)
    rows = compare_settings(x[tr], y[tr], x[va], y[va])
    report = {"source_split": "train", "train_count": len(tr), "validation_count": len(va),
              "split_seed": SPLIT_SEED, "model_seed": 42, "epochs_per_candidate": 1,
              "selection_rule": "highest validation correct count, then lowest validation loss",
              "candidates": rows, "selected": select_best(rows)}
    encoded = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
