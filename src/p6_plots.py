"""Render report figures from the verified P6 summary and archived training metrics."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BLUE = "#225b8d"
TEAL = "#1b8272"
COLORS = dict(A="#777d88", B="#a05a22", C=BLUE, D=TEAL)


def evaluation_figure(folder, summary):
    fig, (rates, differences) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for i, arm in enumerate("ABCD"):
        for metric, shift in (("correct", 0), ("fmt", 5)):
            value = 100 * summary[arm][metric]
            rates.barh(i + shift, value, height=0.7, color=COLORS[arm])
            rates.text(value + 1, i + shift, f"{value:.2f}%", va="center", fontsize=9)
    rates.set(yticks=[0, 1, 2, 3, 5, 6, 7, 8], yticklabels=list("ABCDABCD"),
              xlim=(0, 116), xticks=[0, 25, 50, 75, 100], xlabel="Rate (%)",
              title="GSM8K test · 1,319 questions per arm")
    rates.invert_yaxis()
    rates.text(63, 1.5, "Numeric accuracy", fontsize=10, va="center")
    rates.text(28, 4.0, "Format compliance", fontsize=10, va="center")
    effects = summary["D-C"]
    for i, (metric, color) in enumerate(((effects, BLUE), (effects["format"], TEAL))):
        point = 100 * metric["difference"]
        lo, hi = (100 * value for value in metric["ci95"])
        differences.errorbar(point, i, xerr=[[point - lo], [hi - point]], color=color,
                             fmt="o", linewidth=2, capsize=5, markersize=6)
        differences.text(0, i + 0.24, f"{point:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]",
                         ha="center", fontsize=9, color=color)
    differences.axvline(0, color="#9ca3af", linestyle="--", linewidth=1)
    differences.set(yticks=[0, 1], yticklabels=["Numeric accuracy", "Format compliance"],
                    ylim=(1.6, -0.45), xlim=(-2.05, 2.05), xlabel="D minus C (percentage points)",
                    title="Paired differences · 95% bootstrap CI")
    fig.savefig(folder / "paired-effects.png", dpi=180)
    plt.close(fig)


def training_figure(folder):
    data = {}
    for arm in "BCD":
        with (folder / "training" / f"{arm}.csv").open(newline="") as file:
            data[arm] = list(csv.DictReader(file))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), layout="constrained")
    for ax, (title, key, arms, scale) in zip(axes.flat, (
        ("B · SFT training loss", "loss", "B", 1),
        ("C/D · correct sampled answers", "answer_reward", "CD", 100),
        ("C/D · format compliance", "format_rate", "CD", 100),
        ("C/D · tied groups under the active reward", "active_tie_rate", "CD", 100),
    )):
        for arm in arms:
            xs = [int(row["step"]) for row in data[arm]]
            ys = [scale * float(row[key]) for row in data[arm]]
            rolling = [mean(ys[i-19:i+1]) for i in range(19, len(ys))]
            ax.plot(xs, ys, color=COLORS[arm], linewidth=0.55, alpha=0.16)
            ax.plot(xs[19:], rolling, color=COLORS[arm], linewidth=1.9, label=arm)
        ax.set(title=title, xlabel="Optimizer update", ylabel="Loss" if scale == 1 else "Rate (%)")
        ax.legend(frameon=False, loc="best")
        ax.grid(axis="y", linewidth=0.6, alpha=0.2)
    fig.suptitle("Training trajectories · lines show trailing 20-update averages", fontsize=13)
    fig.savefig(folder / "training-curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False, "font.size": 10})
    evaluation_figure(args.folder, json.loads((args.folder / "summary.json").read_text()))
    training_figure(args.folder)


if __name__ == "__main__":
    main()
