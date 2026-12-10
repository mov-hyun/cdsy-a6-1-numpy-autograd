"""같은 10개 시드에서 초기화 방식별 XOR 100 epoch 결과를 비교한다."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from train_xor import run_xor


def compare_seeds(seeds=range(10)):
    rows = []
    for seed in seeds:
        for init in ("zero", "random", "he"):
            last = run_xor(init, seed=seed, epochs=100)[-1]
            rows.append({"seed": seed, "init": init, "epoch": last.epoch,
                         "loss": last.loss, "accuracy": last.accuracy})
    return rows


def summarize(rows):
    summary = []
    for init in dict.fromkeys(row["init"] for row in rows):
        group = [row for row in rows if row["init"] == init]
        losses = [row["loss"] for row in group]
        summary.append({"init": init, "mean_loss": mean(losses), "sample_sd": stdev(losses),
                        "perfect_count": sum(row["accuracy"] == 1 for row in group)})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/xor_seeds.csv"))
    args = parser.parse_args()
    rows = compare_seeds()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for result in summarize(rows):
        print(f"{result['init']:6} loss={result['mean_loss']:.6f} ± {result['sample_sd']:.6f} "
              f"(sample SD), 4/4 correct in {result['perfect_count']}/10 runs")


if __name__ == "__main__":
    main()
