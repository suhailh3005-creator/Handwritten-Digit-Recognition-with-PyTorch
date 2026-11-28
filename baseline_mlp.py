"""Train the baseline MNIST MLP."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from phase1_data_exploration import SEED, create_data_loaders
from models import BaselineMLP


BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 15
RESULTS_DIR = Path("results")
CHECKPOINT_PATH = RESULTS_DIR / "baseline_mlp_best.pt"
HISTORY_PATH = RESULTS_DIR / "baseline_mlp_history.json"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: Adam | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            if labels.dtype != torch.long:
                raise TypeError(f"Expected labels with dtype torch.long; got {labels.dtype}.")
            if images.ndim != 4 or images.shape[1:] != (1, 28, 28):
                raise ValueError(
                    "Expected image batches shaped [batch, 1, 28, 28]; "
                    f"got {tuple(images.shape)}."
                )

            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            if logits.shape != (labels.shape[0], 10):
                raise ValueError(
                    f"Expected model logits shaped [batch, 10]; got {tuple(logits.shape)}."
                )
            loss = loss_function(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size

    if total_examples == 0:
        raise ValueError("The data loader produced no examples.")
    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    optimizer: Adam,
    loss_function: nn.Module,
    device: torch.device,
    epochs: int,
    checkpoint_path: Path = CHECKPOINT_PATH,
    history_path: Path = HISTORY_PATH,
    architecture: str = "BaselineMLP(784, 128, 10)",
) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    best_validation_loss = float("inf")
    config = {
        "architecture": architecture,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": epochs,
        "seed": SEED,
        "normalization_mean": 0.1307,
        "normalization_std": 0.3081,
    }

    for epoch in range(1, epochs + 1):
        start_time = time.perf_counter()
        train_metrics = run_epoch(model, train_loader, loss_function, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, loss_function, device)
        duration = time.perf_counter() - start_time

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "validation_loss": validation_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_accuracy": validation_metrics["accuracy"],
            "epoch_duration_seconds": duration,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {row['train_loss']:.4f} | "
            f"val loss {row['validation_loss']:.4f} | "
            f"train acc {row['train_accuracy']:.4%} | "
            f"val acc {row['validation_accuracy']:.4%} | "
            f"{duration:.1f}s"
        )

        if row["validation_loss"] < best_validation_loss:
            best_validation_loss = row["validation_loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_loss": best_validation_loss,
                    "config": config,
                },
                checkpoint_path,
            )

    with history_path.open("w", encoding="utf-8") as history_file:
        json.dump(history, history_file, indent=2)
    return history


def main() -> None:
    seed_everything()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    print(f"Selected device: {device}")

    train_loader, validation_loader, _test_loader = create_data_loaders()
    model = BaselineMLP().to(device)
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Trainable parameters: {trainable_parameters:,}")

    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        loss_function=loss_function,
        device=device,
        epochs=EPOCHS,
    )
    print(f"Best validation checkpoint: {CHECKPOINT_PATH}")
    print(f"Epoch history: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
