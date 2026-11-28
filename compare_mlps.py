"""Compare the saved MLP training histories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from models import BaselineMLP, ImprovedMLP


RESULTS_DIR = Path("results")
MODEL_HISTORIES = {
    "Baseline MLP": RESULTS_DIR / "baseline_mlp_history.json",
    "Improved MLP": RESULTS_DIR / "improved_mlp_history.json",
}


def read_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run both baseline_mlp.py and improved_mlp.py first."
        )
    with path.open(encoding="utf-8") as history_file:
        history = json.load(history_file)
    if not history:
        raise ValueError(f"Training history is empty: {path}")
    return history


def summarize(history: list[dict[str, Any]], parameter_count: int) -> dict[str, Any]:
    best_loss_row = min(history, key=lambda row: row["validation_loss"])
    best_accuracy_row = max(history, key=lambda row: row["validation_accuracy"])
    final_row = history[-1]
    return {
        "epochs": len(history),
        "trainable_parameters": parameter_count,
        "best_validation_loss": best_loss_row["validation_loss"],
        "best_validation_loss_epoch": best_loss_row["epoch"],
        "validation_accuracy_at_best_loss": best_loss_row["validation_accuracy"],
        "generalization_gap_at_best_loss": (
            best_loss_row["train_accuracy"] - best_loss_row["validation_accuracy"]
        ),
        "best_validation_accuracy": best_accuracy_row["validation_accuracy"],
        "best_validation_accuracy_epoch": best_accuracy_row["epoch"],
        "final_train_loss": final_row["train_loss"],
        "final_validation_loss": final_row["validation_loss"],
        "final_train_accuracy": final_row["train_accuracy"],
        "final_validation_accuracy": final_row["validation_accuracy"],
    }


def plot_histories(histories: dict[str, list[dict[str, Any]]]) -> None:
    for metric, ylabel, filename in (
        ("loss", "Cross-entropy loss", "mlp_loss_curves.png"),
        ("accuracy", "Accuracy", "mlp_accuracy_curves.png"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        for model_name, history in histories.items():
            epochs = [row["epoch"] for row in history]
            axis.plot(epochs, [row[f"train_{metric}"] for row in history], label=f"{model_name} train")
            axis.plot(epochs, [row[f"validation_{metric}"] for row in history], linestyle="--", label=f"{model_name} validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.set_title(f"MLP {ylabel.lower()} by epoch")
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / filename, dpi=150)
        plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    histories = {name: read_history(path) for name, path in MODEL_HISTORIES.items()}
    baseline = BaselineMLP()
    improved = ImprovedMLP()
    parameter_counts = {
        "Baseline MLP": sum(parameter.numel() for parameter in baseline.parameters()),
        "Improved MLP": sum(parameter.numel() for parameter in improved.parameters()),
    }
    comparison = {
        name: summarize(history, parameter_counts[name])
        for name, history in histories.items()
    }

    with (RESULTS_DIR / "mlp_comparison.json").open("w", encoding="utf-8") as output_file:
        json.dump(comparison, output_file, indent=2)
    plot_histories(histories)

    print("Validation-based comparison (test set not used):")
    for name, metrics in comparison.items():
        gap_percent = 100 * metrics["generalization_gap_at_best_loss"]
        print(
            f"{name}: params={metrics['trainable_parameters']:,}, "
            f"best val loss={metrics['best_validation_loss']:.4f} "
            f"(epoch {metrics['best_validation_loss_epoch']}), "
            f"best val accuracy={metrics['best_validation_accuracy']:.4%} "
            f"(epoch {metrics['best_validation_accuracy_epoch']}), "
            f"gap at best-loss checkpoint={gap_percent:.2f} percentage points"
        )
    print("Saved results/mlp_comparison.json and the two MLP curve plots.")


if __name__ == "__main__":
    main()
