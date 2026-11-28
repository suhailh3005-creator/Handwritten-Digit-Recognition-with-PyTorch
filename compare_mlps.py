"""Compare the saved MLP training histories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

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
        ("loss", "Cross-entropy loss", "mlp_loss_side_by_side.png"),
        ("accuracy", "Accuracy", "mlp_accuracy_side_by_side.png"),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

        for axis, (model_name, history) in zip(axes, histories.items(), strict=True):
            epochs = [row["epoch"] for row in history]
            axis.plot(
                epochs,
                [row[f"train_{metric}"] for row in history],
                color="#3973B7",
                linewidth=2,
                marker="o",
                markersize=3,
                label="Training",
            )
            axis.plot(
                epochs,
                [row[f"validation_{metric}"] for row in history],
                color="#D95F02",
                linewidth=2,
                marker="o",
                markersize=3,
                linestyle="--",
                label="Validation",
            )
            axis.set_title(model_name, fontsize=12)
            axis.set_xlabel("Epoch")
            axis.grid(True, alpha=0.3)
            axis.legend(loc="upper right" if metric == "loss" else "lower right")

        axes[0].set_ylabel(ylabel)
        figure.suptitle(
            f"Baseline and Improved MLP {ylabel} Curves",
            fontsize=14,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(RESULTS_DIR / filename, dpi=180, bbox_inches="tight")
        plt.close(figure)


def plot_prediction_examples() -> None:
    names = ("baseline", "improved")
    figure, axes = plt.subplots(1, 2, figsize=(15, 8.2))

    for axis, model_name in zip(axes, names, strict=True):
        image_path = RESULTS_DIR / f"{model_name}_mlp_predictions.png"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing prediction examples: {image_path}")

        example_image = Image.open(image_path).convert("RGB")
        axis.imshow(example_image)
        title = "Baseline MLP" if model_name == "baseline" else "Improved MLP"
        axis.set_title(f"{title}: Correct and Misclassified Examples", fontsize=12)
        axis.axis("off")

    figure.suptitle(
        "MNIST Prediction Examples with Actual and Predicted Labels",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.0)
    figure.savefig(
        RESULTS_DIR / "mlp_prediction_examples_side_by_side.png",
        dpi=180,
        bbox_inches="tight",
    )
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
    plot_prediction_examples()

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
    print("Saved results/mlp_comparison.json and the MLP curve and prediction example plots.")


if __name__ == "__main__":
    main()
