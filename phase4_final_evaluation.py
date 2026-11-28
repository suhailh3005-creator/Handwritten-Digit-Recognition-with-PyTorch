"""Evaluate the trained MLP checkpoints on the MNIST test set."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST

from baseline_mlp import BATCH_SIZE, RESULTS_DIR, select_device
from models import BaselineMLP, ImprovedMLP
from phase1_data_exploration import DATA_DIR, MNISTDataset, MNIST_MEAN, MNIST_STD


CLASS_LABELS = list(range(10))
TEST_SIZE = 10_000
OUTPUT_JSON = RESULTS_DIR / "final_test_evaluation.json"
CHECKPOINTS = {
    "baseline": RESULTS_DIR / "baseline_mlp_best.pt",
    "improved": RESULTS_DIR / "improved_mlp_best.pt",
}
VALIDATION_RESULTS_PATH = RESULTS_DIR / "mlp_comparison.json"


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Load the saved model weights and checkpoint metadata."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint has no model_state_dict: {checkpoint_path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return checkpoint


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    example_limit: int = 5,
) -> dict[str, Any]:
    """Evaluate every test example and retain a few correct/error images."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_true: list[int] = []
    all_predicted: list[int] = []
    correct_examples: list[dict[str, Any]] = []
    incorrect_examples: list[dict[str, Any]] = []

    with torch.inference_mode():
        for images, labels in test_loader:
            if labels.dtype != torch.long:
                raise TypeError(f"Expected torch.long labels; received {labels.dtype}.")
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            if logits.shape != (labels.shape[0], 10):
                raise ValueError(
                    f"Expected logits shaped [batch, 10], received {tuple(logits.shape)}."
                )
            loss = loss_function(logits, labels)
            predictions = logits.argmax(dim=1)

            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            true_values = labels.cpu().tolist()
            predicted_values = predictions.cpu().tolist()
            all_true.extend(true_values)
            all_predicted.extend(predicted_values)

            for index, (actual, predicted) in enumerate(zip(true_values, predicted_values)):
                if actual == predicted and len(correct_examples) < example_limit:
                    correct_examples.append(
                        {"image": images[index].cpu(), "actual": actual, "predicted": predicted}
                    )
                elif actual != predicted and len(incorrect_examples) < example_limit:
                    incorrect_examples.append(
                        {"image": images[index].cpu(), "actual": actual, "predicted": predicted}
                    )

    if total_samples != TEST_SIZE:
        raise ValueError(f"Expected {TEST_SIZE} test samples, evaluated {total_samples}.")
    if not math.isfinite(total_loss):
        raise ValueError(f"Test loss is not finite: {total_loss}")

    return {
        "test_loss": total_loss / total_samples,
        "sample_count": total_samples,
        "y_true": all_true,
        "y_predicted": all_predicted,
        "correct_examples": correct_examples,
        "incorrect_examples": incorrect_examples,
    }


def calculate_metrics(y_true: list[int], y_predicted: list[int]) -> dict[str, Any]:
    """Calculate overall and per-digit classification metrics."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_predicted,
        labels=CLASS_LABELS,
        zero_division=0,
    )
    per_class = {
        str(label): {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(CLASS_LABELS)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "macro_precision": float(
            precision_score(
                y_true,
                y_predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1_score": float(
            f1_score(
                y_true,
                y_predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_predicted, labels=CLASS_LABELS
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_predicted,
            labels=CLASS_LABELS,
            target_names=[str(label) for label in CLASS_LABELS],
            zero_division=0,
            digits=4,
        ),
        "classification_report_dict": classification_report(
            y_true,
            y_predicted,
            labels=CLASS_LABELS,
            target_names=[str(label) for label in CLASS_LABELS],
            zero_division=0,
            output_dict=True,
        ),
    }


def plot_confusion_matrix(
    matrix: list[list[int]],
    model_name: str,
    output_path: Path,
) -> None:
    """Save a labeled confusion matrix with true labels by row."""
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(np.asarray(matrix), interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of test images")
    axis.set(
        xticks=CLASS_LABELS,
        yticks=CLASS_LABELS,
        xlabel="Predicted digit",
        ylabel="True digit",
        title=f"{model_name} confusion matrix",
    )
    threshold = max(max(row) for row in matrix) / 2
    for row_index, row in enumerate(matrix):
        for column_index, count in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(count),
                ha="center",
                va="center",
                color="white" if count > threshold else "black",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def show_prediction_examples(
    correct_examples: list[dict[str, Any]],
    incorrect_examples: list[dict[str, Any]],
    model_name: str,
    output_path: Path,
) -> None:
    """Save correctly and incorrectly classified examples, undoing normalization."""
    count = max(len(correct_examples), len(incorrect_examples))
    if count == 0:
        raise ValueError(f"No prediction examples were collected for {model_name}.")
    figure, axes = plt.subplots(2, count, figsize=(2.4 * count, 7.0), squeeze=False)
    rows = (correct_examples, incorrect_examples)

    for row_index, examples in enumerate(rows):
        for column_index, axis in enumerate(axes[row_index]):
            if column_index >= len(examples):
                axis.axis("off")
                continue
            example = examples[column_index]
            image = example["image"].squeeze(0) * MNIST_STD + MNIST_MEAN
            image = image.clamp(0.0, 1.0).numpy()
            axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
            section = "CORRECT" if row_index == 0 else "INCORRECT"
            axis.set_title(
                f"{section}\nTrue: {example['actual']} | Pred: {example['predicted']}",
                color="darkgreen" if row_index == 0 else "darkred",
                fontsize=9,
            )
            axis.axis("off")

    figure.suptitle(f"{model_name}: correct and incorrect test predictions")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), h_pad=2.6, w_pad=0.4)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_results(results: dict[str, Any], output_path: Path) -> None:
    """Write test metrics and validation references to JSON."""
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2, allow_nan=False)


def load_validation_results() -> dict[str, Any]:
    if not VALIDATION_RESULTS_PATH.is_file():
        raise FileNotFoundError(
            f"Expected prior validation comparison at {VALIDATION_RESULTS_PATH}."
        )
    with VALIDATION_RESULTS_PATH.open(encoding="utf-8") as validation_file:
        return json.load(validation_file)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    print(f"Selected device: {device}")
    print("Evaluation uses only the official MNIST test split; no training or tuning.")

    raw_test = MNIST(root=DATA_DIR, train=False, download=True)
    test_dataset = MNISTDataset(raw_test)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    if len(test_dataset) != TEST_SIZE:
        raise ValueError(f"Expected official test set size {TEST_SIZE}; found {len(test_dataset)}.")

    previous_validation = load_validation_results()
    model_definitions: dict[str, tuple[nn.Module, Path, str]] = {
        "baseline": (BaselineMLP(), CHECKPOINTS["baseline"], "Baseline MLP"),
        "improved": (ImprovedMLP(), CHECKPOINTS["improved"], "Improved MLP"),
    }
    loss_function = nn.CrossEntropyLoss()
    final_results: dict[str, Any] = {
        "evaluation_protocol": {
            "dataset": "Official MNIST test split",
            "test_samples": TEST_SIZE,
            "batch_size": BATCH_SIZE,
            "checkpoint_selection": "Best validation-loss checkpoint from prior training",
            "test_set_used_for_training_or_selection": False,
            "normalization_mean": MNIST_MEAN,
            "normalization_std": MNIST_STD,
            "labels": CLASS_LABELS,
            "device": str(device),
        },
        "models": {},
    }

    comparison_rows: dict[str, dict[str, Any]] = {}
    for model_key, (model, checkpoint_path, display_name) in model_definitions.items():
        checkpoint = load_checkpoint(model, checkpoint_path, device)
        evaluation = evaluate_model(model, test_loader, loss_function, device)
        metrics = calculate_metrics(evaluation["y_true"], evaluation["y_predicted"])
        if len(metrics["confusion_matrix"]) != 10 or any(
            len(row) != 10 for row in metrics["confusion_matrix"]
        ):
            raise ValueError(f"{display_name} confusion matrix is not 10 x 10.")
        if evaluation["sample_count"] != TEST_SIZE:
            raise ValueError(f"{display_name} did not process the complete test set.")

        confusion_path = RESULTS_DIR / f"{model_key}_mlp_confusion_matrix.png"
        prediction_path = RESULTS_DIR / f"{model_key}_mlp_predictions.png"
        plot_confusion_matrix(metrics["confusion_matrix"], display_name, confusion_path)
        show_prediction_examples(
            evaluation["correct_examples"],
            evaluation["incorrect_examples"],
            display_name,
            prediction_path,
        )

        model_validation = previous_validation[display_name]
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        model_result = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "checkpoint_validation_loss": float(checkpoint["validation_loss"]),
            "parameter_count": parameter_count,
            "test_loss": evaluation["test_loss"],
            "test_sample_count": evaluation["sample_count"],
            **metrics,
            "validation_reference": {
                "best_validation_loss": float(model_validation["best_validation_loss"]),
                "best_validation_accuracy": float(model_validation["best_validation_accuracy"]),
                "validation_accuracy_at_best_loss": float(
                    model_validation["validation_accuracy_at_best_loss"]
                ),
            },
            "visualizations": [str(confusion_path), str(prediction_path)],
        }
        final_results["models"][model_key] = model_result
        comparison_rows[model_key] = model_result

        finite_values = [
            model_result["test_loss"],
            model_result["accuracy"],
            model_result["macro_precision"],
            model_result["macro_recall"],
            model_result["macro_f1_score"],
        ]
        if not all(math.isfinite(value) for value in finite_values):
            raise ValueError(f"{display_name} produced a non-finite metric.")
        print(
            f"{display_name}: {evaluation['sample_count']} test samples, "
            f"loss={evaluation['test_loss']:.4f}, accuracy={metrics['accuracy']:.4%}"
        )

    save_results(final_results, OUTPUT_JSON)
    print("\nFinal comparison (checkpoint chosen by validation loss):")
    print(f"{'Metric':<20} {'Baseline MLP':>16} {'Improved MLP':>16}")
    print("-" * 54)
    table_metrics = (
        ("Parameters", "parameter_count", "integer"),
        ("Test loss", "test_loss", "float"),
        ("Test accuracy", "accuracy", "percent"),
        ("Macro precision", "macro_precision", "percent"),
        ("Macro recall", "macro_recall", "percent"),
        ("Macro F1-score", "macro_f1_score", "percent"),
    )
    for label, key, value_type in table_metrics:
        baseline_value = comparison_rows["baseline"][key]
        improved_value = comparison_rows["improved"][key]
        if value_type == "integer":
            baseline_text, improved_text = f"{baseline_value:,}", f"{improved_value:,}"
        elif value_type == "percent":
            baseline_text, improved_text = f"{baseline_value:.4%}", f"{improved_value:.4%}"
        else:
            baseline_text, improved_text = f"{baseline_value:.4f}", f"{improved_value:.4f}"
        print(f"{label:<20} {baseline_text:>16} {improved_text:>16}")

    print(f"\nSaved metrics: {OUTPUT_JSON}")
    print("Generated both confusion matrices and prediction example plots in results/.")


if __name__ == "__main__":
    main()
