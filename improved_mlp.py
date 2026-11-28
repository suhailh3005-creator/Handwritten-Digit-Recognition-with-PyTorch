"""Train the improved MNIST MLP."""

import torch.nn as nn
from torch.optim import Adam

from baseline_mlp import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RESULTS_DIR,
    seed_everything,
    select_device,
    train_model,
)
from models import ImprovedMLP
from phase1_data_exploration import create_data_loaders


CHECKPOINT_PATH = RESULTS_DIR / "improved_mlp_best.pt"
HISTORY_PATH = RESULTS_DIR / "improved_mlp_history.json"


def main() -> None:
    seed_everything()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    print(f"Selected device: {device}")

    train_loader, validation_loader, _test_loader = create_data_loaders()
    model = ImprovedMLP(dropout_probability=0.3).to(device)
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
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
        checkpoint_path=CHECKPOINT_PATH,
        history_path=HISTORY_PATH,
        architecture="ImprovedMLP(784, 256, 128, 10; BatchNorm1d; Dropout=0.3)",
    )
    print(f"Best validation checkpoint: {CHECKPOINT_PATH}")
    print(f"Epoch history: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
