"""XOR 네 점에 대해 초기화 방식만 바꾼 학습 곡선을 저장한다."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core import Tensor
from nn import Linear, ReLU, cross_entropy
from optim import Adam


@dataclass
class Point:
    epoch: int
    loss: float
    accuracy: float


XOR_INPUTS = [[0, 0], [0, 1], [1, 0], [1, 1]]


def run_xor(init, seed=42, epochs=100, snapshots=None):
    x = Tensor.constant(XOR_INPUTS)
    labels = np.array([0, 1, 1, 0])
    rng = np.random.default_rng(seed)
    hidden_layer, activation = Linear(2, 16, init, rng), ReLU()
    output_layer = Linear(16, 2, init, rng)
    opt = Adam(hidden_layer.parameters() + output_layer.parameters(), lr=.03)
    curve = []
    for epoch in range(epochs + 1):
        hidden = activation(hidden_layer(x))
        logits = output_layer(hidden)
        loss = cross_entropy(logits, labels)
        accuracy = np.mean(logits.data.argmax(1) == labels)
        curve.append(Point(epoch, float(loss.data), float(accuracy)))
        if snapshots is not None and epoch in (0, 50):
            snapshots.append({"epoch": epoch, "loss": float(loss.data),
                              "hidden_outputs": hidden.data.tolist(),
                              "hidden_weights": hidden_layer.weight.data.tolist(),
                              "output_weights": output_layer.weight.data.tolist()})
        if epoch < epochs:
            opt.zero_grad()
            loss.backward()
            opt.step()
    return curve


def write_artifacts(curves, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "figures").mkdir(parents=True, exist_ok=True)
    with (root / "reports/xor_history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["init", "epoch", "loss", "accuracy"])
        for name, curve in curves.items():
            writer.writerows((name, p.epoch, p.loss, p.accuracy) for p in curve)

    with plt.style.context("tableau-colorblind10"):
        fig, ax = plt.subplots(figsize=(7.6, 4.3), layout="constrained")
        for (name, curve), style in zip(curves.items(), ["--", "-.", "-"]):
            ax.plot([p.epoch for p in curve], [p.loss for p in curve], style,
                    linewidth=2, label=name.capitalize())
        ax.set(title="XOR loss by weight initialization", xlabel="Epoch",
               ylabel="Mean cross-entropy", ylim=(0, None))
        ax.grid(axis="y", alpha=.25)
        ax.legend()
        fig.savefig(root / "figures/xor_initialization.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    snapshots = []
    curves = {k: run_xor(k, args.seed, snapshots=snapshots if k == "zero" else None)
              for k in ("zero", "random", "he")}
    write_artifacts(curves, args.output)
    record = {"init": "zero", "seed": args.seed, "inputs": XOR_INPUTS, "snapshots": snapshots}
    (args.output / "reports/xor_zero_snapshots.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"XOR | 2-16-2 ReLU | Adam lr=0.03 | full batch=4 | seed={args.seed}")
    print("init      epoch     loss    accuracy")
    for init, curve in curves.items():
        for e in (0, 5, 50, 100):
            print(f"{init:7} {e:7} {curve[e].loss:10.6f} {curve[e].accuracy:9.1%}")
    zero, he = curves["zero"], curves["he"]
    return int(not (abs(zero[50].loss - zero[0].loss) < 1e-12
                    and any(p.loss < .1 or p.accuracy >= .95 for p in he[1:])))


if __name__ == "__main__":
    raise SystemExit(main())
