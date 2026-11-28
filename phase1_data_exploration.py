"""Inspect MNIST and prepare the train, validation, and test loaders."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST


SEED = 42
BATCH_SIZE = 128
DATA_DIR = Path("data")
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class MNISTDataset(Dataset[tuple[Tensor, Tensor]]):
    """Apply the project normalization and return tensors from an MNIST dataset."""

    def __init__(self, base_dataset: MNIST, indices: Sequence[int] | None = None):
        self.base_dataset = base_dataset
        self.indices = list(range(len(base_dataset))) if indices is None else list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        source_index = self.indices[index]
        image, label = self.base_dataset[source_index]

        image_array = np.asarray(image, dtype=np.uint8).copy()
        image_tensor = torch.from_numpy(image_array).to(torch.float32).div_(255.0)
        image_tensor = image_tensor.unsqueeze(0)
        image_tensor = (image_tensor - MNIST_MEAN) / MNIST_STD

        label_tensor = torch.tensor(label, dtype=torch.long)
        return image_tensor, label_tensor


def show_samples(dataset: MNIST, count: int = 25) -> None:
    """Plot a small grid of training examples."""
    figure, axes = plt.subplots(5, 5, figsize=(8, 8))
    for index, axis in enumerate(axes.flat):
        image, label = dataset[index]
        axis.imshow(image, cmap="gray")
        axis.set_title(f"Label: {label}")
        axis.axis("off")
    figure.suptitle("MNIST training samples")
    figure.tight_layout()
    plt.show()


def create_data_loaders(
    raw_train: MNIST | None = None,
    raw_test: MNIST | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create the seeded 54,000/6,000/10,000 split used by the models."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if raw_train is None:
        raw_train = MNIST(root=DATA_DIR, train=True, download=True)
    if raw_test is None:
        raw_test = MNIST(root=DATA_DIR, train=False, download=True)

    all_indices = np.arange(len(raw_train))
    train_indices, validation_indices = train_test_split(
        all_indices,
        test_size=6000,
        random_state=SEED,
        shuffle=True,
        stratify=raw_train.targets.numpy(),
    )
    train_dataset = MNISTDataset(raw_train, train_indices)
    validation_dataset = MNISTDataset(raw_train, validation_indices)
    test_dataset = MNISTDataset(raw_test)

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator
    )
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, validation_loader, test_loader


def main() -> None:
    seed_everything()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_train = MNIST(root=DATA_DIR, train=True, download=True)
    raw_test = MNIST(root=DATA_DIR, train=False, download=True)

    print("Official training images:", len(raw_train))
    print("Official test images:", len(raw_test))
    print("Source image dimensions: 28 x 28 grayscale")
    print("Raw image dtype:", np.asarray(raw_train[0][0]).dtype)
    print("Raw image pixel range:", (int(raw_train.data.min()), int(raw_train.data.max())))
    print("Raw label dtype:", raw_train.targets.dtype)
    print("Number of classes:", len(torch.unique(raw_train.targets)))

    show_samples(raw_train)

    train_loader, validation_loader, test_loader = create_data_loaders(raw_train, raw_test)

    print(
        "Split sizes: "
        f"train={len(train_loader.dataset)}, "
        f"validation={len(validation_loader.dataset)}, "
        f"test={len(test_loader.dataset)}"
    )
    images, labels = next(iter(train_loader))
    print("Batch image shape:", tuple(images.shape))
    print("Batch image dtype:", images.dtype)
    print("Batch label shape:", tuple(labels.shape))
    print("Batch label dtype:", labels.dtype)
    print(f"Standardized batch pixel range: ({images.min().item():.3f}, {images.max().item():.3f})")

    assert images.shape == (BATCH_SIZE, 1, 28, 28)
    assert labels.shape == (BATCH_SIZE,)
    assert images.dtype == torch.float32
    assert labels.dtype == torch.long
    assert len(train_loader.dataset) == 54_000
    assert len(validation_loader.dataset) == 6_000
    assert len(test_loader.dataset) == 10_000

    print("Phase 1 batch and split checks passed.")


if __name__ == "__main__":
    main()
