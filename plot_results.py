"""Generate charts from verified evaluation metrics and optional loss logs.

Historical loss curves are only plotted if the corresponding CSV files exist
in logs/. Missing logs are skipped, never filled with invented data.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
RESULTS_PATH = ROOT / "results" / "evaluation_results.json"
PLOTS_DIR = ROOT / "plots"
LOGS_DIR = ROOT / "logs"


def plot_history(csv_path, title, output_path):
    if not csv_path.exists():
        print(f"[skip] No history log at {csv_path}. Curve not generated.")
        return

    steps, train_losses, val_losses = [], [], []

    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    if not steps:
        print(f"[skip] History log is empty: {csv_path}")
        return

    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, train_losses, marker="o", label="Train loss")
    plt.plot(steps, val_losses, marker="o", label="Validation loss")
    plt.xlabel("Iteration")
    plt.ylabel("Cross-entropy loss")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[saved] {output_path}")


def plot_final_comparison(summary, output_path):
    finetuned = summary["finetuned"]["fixed_batch_val_loss"]
    scratch = summary["scratch"]["fixed_batch_val_loss"]
    reduction = summary["relative_loss_reduction_percent"]

    labels = ["Pretrained + fine-tuned", "Scratch (random init)"]
    values = [finetuned, scratch]
    colors = ["#2E86AB", "#D1495B"]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    bars = ax.bar(labels, values, color=colors, width=0.55)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    ax.set_ylabel("Validation cross-entropy loss")
    ax.set_title("Tiny Shakespeare validation loss (200 fixed batches)")
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.5,
        0.90,
        f"Relative loss reduction: {reduction:.2f}%",
        ha="center",
        transform=ax.transAxes,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[saved] {output_path}")


def plot_validation_summary(summary, output_path):
    finetuned = summary["finetuned"]
    scratch = summary["scratch"]

    labels = ["Pretrained + fine-tuned", "Scratch (random init)"]
    recorded = [
        finetuned["checkpoint_best_val_loss"],
        scratch["checkpoint_best_val_loss"],
    ]
    fixed = [
        finetuned["fixed_batch_val_loss"],
        scratch["fixed_batch_val_loss"],
    ]

    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars1 = ax.bar(
        [i - width / 2 for i in x],
        recorded,
        width=width,
        label="Best validation loss during training (checkpoint metadata)",
        color="#8AB17D",
    )
    bars2 = ax.bar(
        [i + width / 2 for i in x],
        fixed,
        width=width,
        label="Final fixed-batch validation loss (200 identical batches)",
        color="#2E86AB",
    )

    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f"{bar.get_height():.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Validation cross-entropy loss")
    ax.set_title("Tiny Shakespeare validation loss: recorded vs fixed-batch")
    ax.set_ylim(0, max(recorded + fixed) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[saved] {output_path}")


def main():
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{RESULTS_PATH} not found. Run evaluate_comparison.py first."
        )

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH, encoding="utf-8") as f:
        summary = json.load(f)

    plot_final_comparison(
        summary,
        PLOTS_DIR / "final_validation_comparison.png",
    )
    plot_validation_summary(
        summary,
        PLOTS_DIR / "validation_loss_summary.png",
    )

    plot_history(
        LOGS_DIR / "pretrain_history.csv",
        "Pretraining on WikiText-103",
        PLOTS_DIR / "pretrain_loss_curve.png",
    )
    plot_history(
        LOGS_DIR / "finetune_history.csv",
        "Fine-tuning on Tiny Shakespeare",
        PLOTS_DIR / "finetune_loss_curve.png",
    )
    plot_history(
        LOGS_DIR / "scratch_history.csv",
        "Scratch training on Tiny Shakespeare",
        PLOTS_DIR / "scratch_loss_curve.png",
    )


if __name__ == "__main__":
    main()
