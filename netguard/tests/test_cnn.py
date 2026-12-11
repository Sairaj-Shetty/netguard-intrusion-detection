"""Shape and validation tests for the PyTorch flow CNN."""
from __future__ import annotations

import pytest
import torch

from src.models.cnn import FlowCNN


def test_cnn_produces_class_logits() -> None:
    """A valid batch returns one five-class logit vector per row."""
    model = FlowCNN(feature_count=16, class_count=5)
    logits = model(torch.zeros((3, 16), dtype=torch.float32))
    assert tuple(logits.shape) == (3, 5)


def test_cnn_rejects_wrong_feature_shape() -> None:
    """Wrong feature count is rejected with a descriptive validation error."""
    model = FlowCNN(feature_count=16)
    with pytest.raises(ValueError, match="Expected tensor shape"):
        model(torch.zeros((3, 15), dtype=torch.float32))


def test_cnn_rejects_too_few_features() -> None:
    """Two pooling stages require at least four feature positions."""
    with pytest.raises(ValueError, match="at least 4"):
        FlowCNN(feature_count=3)
