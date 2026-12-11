"""Small 1D convolutional network for ordered flow-feature vectors."""
from __future__ import annotations

import torch
from torch import nn


class FlowCNN(nn.Module):
    """Conv1d-BatchNorm-ReLU network that classifies one flow per vector."""

    def __init__(self, feature_count: int, class_count: int = 5) -> None:
        """Construct the network for exactly feature_count input values."""
        super().__init__()
        if not isinstance(feature_count, int) or feature_count < 4:
            raise ValueError("feature_count must be an integer of at least 4")
        if not isinstance(class_count, int) or class_count < 2:
            raise ValueError("class_count must be an integer of at least 2")
        self.feature_count = feature_count
        self.network = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(64 * (feature_count // 4), 128), nn.ReLU(), nn.Dropout(p=0.25),
            nn.Linear(128, class_count),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits for shape (batch, features)."""
        try:
            if values.ndim != 2 or values.shape[1] != self.feature_count:
                raise ValueError(f"Expected tensor shape (batch, {self.feature_count}), got {tuple(values.shape)}")
            if not torch.is_floating_point(values):
                raise TypeError("CNN input must be a floating-point tensor")
            return self.network(values.unsqueeze(1))
        except Exception as exc:
            if isinstance(exc, (ValueError, TypeError)):
                raise
            raise RuntimeError(f"CNN forward pass failed: {exc}") from exc
