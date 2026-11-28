"""Create presentation-ready comparison figures from saved experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

# Write figures without requiring a desktop display or interactive backend.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
BASELINE_HISTORY = RESULTS_DIR / "baseline_mlp_history.json"
IMPROVED_HISTORY = RESULTS_DIR / "improved_mlp_history.json"
BASELINE_PREDICTIONS = RESULTS_DIR / "baseline_mlp_predictions.png"
IMPROVED_PREDICTIONS = RESULTS_DIR / "improved_mlp_predictions.png"


def load_history(path: Path) -> list[dict[str, float | int]]:
    """Read and validate one saved epoch history."""
    if not path.is_file():
        raise FileNotFoundError(f"Training history not found: {path}")
    with path.open(encoding="utf-8") as history_file:
        history = json.load(history_file)
    required_fields = {"epoch", "train_loss", "validation_loss"}
    if not history or not required_fields.issubset(history[0]):
        raise ValueError(f"History is empty or missing required loss fields: {path}")
    return history


def load_misclassified_panel(path: Path) -> np.ndarray:
    """Crop the misclassified examples from a saved prediction figure."""
    if not path.is_file():
        raise FileNotFoundError(f"Saved prediction examples not found: {path}")
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)
    # Red text marks the error row in the saved prediction figure.
    red_text = (pixels[:, :, 0] > 120) & (pixels[:, :, 1] < 100) & (pixels[:, :, 2] < 100)
    label_rows = np.flatnonzero(red_text.any(axis=1))
    if label_rows.size == 0:
        raise ValueError(f"Could not locate the existing misclassification labels in {path}")

    crop_top = max(0, int(label_rows[0]) - 18)
    return np.asarray(image.crop((0, crop_top, image.width, image.height)))


def draw_loss_panel(axis: Axes, history: list[dict[str, float | int]], title: str) -> None:
    epochs = [int(row["epoch"]) for row in history]
    training_loss = [float(row["train_loss"]) for row in history]
    validation_loss = [float(row["validation_loss"]) for row in history]

    axis.plot(epochs, training_loss, color="tab:blue", linewidth=2.2, label="Training loss")
    axis.plot(
        epochs,
        validation_loss,
        color="tab:orange",
        linewidth=2.2,
        linestyle="--",
        label="Validation loss",
    )
    axis.set_title(title, fontsize=14, weight="bold")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Cross-entropy loss")
    axis.set_xticks(epochs)
    axis.grid(True, linestyle=":", linewidth=0.8, alpha=0.65)
    axis.legend(frameon=True)


def plot_loss_comparison(
    baseline_history: list[dict[str, float | int]],
    improved_history: list[dict[str, float | int]],
    output_path: Path,
) -> None:
    """Save baseline and improved loss curves in side-by-side subplots."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True, layout="constrained")
    draw_loss_panel(axes[0], baseline_history, "Baseline MLP")
    draw_loss_panel(axes[1], improved_history, "Improved MLP")
    figure.suptitle("MNIST training and validation loss", fontsize=17, weight="bold")
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)


def plot_misclassified_comparison(
    baseline_panel: np.ndarray,
    improved_panel: np.ndarray,
    output_path: Path,
) -> None:
    """Save existing misclassified examples for both models in one figure."""
    figure, axes = plt.subplots(2, 1, figsize=(15, 9), layout="constrained")
    for axis, image, title in (
        (axes[0], baseline_panel, "Baseline MLP — existing misclassified examples"),
        (axes[1], improved_panel, "Improved MLP — existing misclassified examples"),
    ):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(title, fontsize=13, weight="bold", pad=10)
        axis.axis("off")
    figure.suptitle("Test-set errors (true and predicted labels)", fontsize=17, weight="bold")
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)


def plot_overview(
    baseline_history: list[dict[str, float | int]],
    improved_history: list[dict[str, float | int]],
    baseline_panel: np.ndarray,
    improved_panel: np.ndarray,
    output_path: Path,
) -> None:
    """Save one overview containing side-by-side curves and both error panels."""
    figure = plt.figure(figsize=(16, 13), layout="constrained")
    grid = figure.add_gridspec(3, 2, height_ratios=(1.0, 0.82, 0.82))

    baseline_axis = figure.add_subplot(grid[0, 0])
    improved_axis = figure.add_subplot(grid[0, 1], sharey=baseline_axis)
    draw_loss_panel(baseline_axis, baseline_history, "Baseline MLP")
    draw_loss_panel(improved_axis, improved_history, "Improved MLP")
    figure.suptitle("MNIST MLP training and error analysis", fontsize=18, weight="bold")

    for axis, image, title in (
        (figure.add_subplot(grid[1, :]), baseline_panel, "Baseline MLP errors"),
        (figure.add_subplot(grid[2, :]), improved_panel, "Improved MLP errors"),
    ):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(f"{title} — true and predicted labels", fontsize=13, weight="bold")
        axis.axis("off")

    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline_history = load_history(BASELINE_HISTORY)
    improved_history = load_history(IMPROVED_HISTORY)
    baseline_panel = load_misclassified_panel(BASELINE_PREDICTIONS)
    improved_panel = load_misclassified_panel(IMPROVED_PREDICTIONS)

    curve_path = RESULTS_DIR / "mlp_training_loss_comparison.png"
    errors_path = RESULTS_DIR / "mlp_misclassified_examples_comparison.png"
    overview_path = RESULTS_DIR / "mlp_training_and_error_analysis.png"
    plot_loss_comparison(baseline_history, improved_history, curve_path)
    plot_misclassified_comparison(baseline_panel, improved_panel, errors_path)
    plot_overview(
        baseline_history,
        improved_history,
        baseline_panel,
        improved_panel,
        overview_path,
    )

    for output_path in (curve_path, errors_path, overview_path):
        print(f"Saved {output_path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
