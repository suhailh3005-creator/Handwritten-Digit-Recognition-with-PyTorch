"""MLP architectures used for the MNIST comparison."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class BaselineMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(28 * 28, 128)
        self.activation = nn.ReLU()
        self.output = nn.Linear(128, 10)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (1, 28, 28):
            raise ValueError(
                "BaselineMLP expects images shaped [batch, 1, 28, 28]; "
                f"received {tuple(images.shape)}."
            )
        features = torch.flatten(images, start_dim=1)
        features = self.activation(self.hidden(features))
        return self.output(features)


class ImprovedMLP(nn.Module):
    def __init__(self, dropout_probability: float = 0.3) -> None:
        super().__init__()
        self.hidden1 = nn.Linear(28 * 28, 256)
        self.normalization1 = nn.BatchNorm1d(256)
        self.activation1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_probability)

        self.hidden2 = nn.Linear(256, 128)
        self.normalization2 = nn.BatchNorm1d(128)
        self.activation2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_probability)

        self.output = nn.Linear(128, 10)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (1, 28, 28):
            raise ValueError(
                "ImprovedMLP expects images shaped [batch, 1, 28, 28]; "
                f"received {tuple(images.shape)}."
            )
        features = torch.flatten(images, start_dim=1)
        features = self.dropout1(
            self.activation1(self.normalization1(self.hidden1(features)))
        )
        features = self.dropout2(
            self.activation2(self.normalization2(self.hidden2(features)))
        )
        return self.output(features)
