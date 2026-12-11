"""Offline inference tests using a deterministic fake classifier."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.features import CLASSES
from src.predict import predict_batch, prepare_features


class _Estimator:
    """Fake estimator schema used to make a valid test model bundle."""

    classes_ = np.arange(len(CLASSES))


class _Pipeline:
    """Minimal predict/predict_proba implementation for isolated tests."""

    named_steps = {"model": _Estimator()}

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (
            frame["flow_a"].to_numpy(dtype=np.int64) - 1
        ) % len(CLASSES)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        predictions = self.predict(frame)
        result = np.full(
            (len(frame), len(CLASSES)), 0.01, dtype=np.float64
        )
        result[np.arange(len(frame)), predictions] = 0.96
        return result


def _bundle() -> dict[str, Any]:
    """Create a minimal canonical model bundle."""
    return {"pipeline": _Pipeline(), "feature_names": ["flow_a", "flow_b"],
            "classes": list(CLASSES), "model_version": "test-model-v1"}


def test_prepare_features_reorders_and_drops_label() -> None:
    """CSV columns can be reordered and optional Label is ignored."""
    frame = pd.DataFrame({"flow_b": [2.0], "Label": ["BENIGN"], "flow_a": [1.0]})
    prepared = prepare_features(frame, ["flow_a", "flow_b"])
    assert prepared.columns.tolist() == ["flow_a", "flow_b"]
    assert prepared.iloc[0].tolist() == [1.0, 2.0]


def test_predict_batch_maps_numeric_ids_and_reports_confidence() -> None:
    """Integer model IDs are mapped through CLASSES, never stringified."""
    frame = pd.DataFrame({"flow_a": [1, 2], "flow_b": [3, 4]})
    result = predict_batch(frame, _bundle(), batch_size=1)
    assert result["predicted_label"].tolist() == [CLASSES[0], CLASSES[1]]
    assert result["confidence"].tolist() == [0.96, 0.96]
    assert result["model_version"].unique().tolist() == ["test-model-v1"]


def test_predict_batch_rejects_missing_feature() -> None:
    """Missing required flow columns fail with their names."""
    with pytest.raises(ValueError, match="missing 1 required feature"):
        predict_batch(pd.DataFrame({"flow_a": [1]}), _bundle())


def test_predict_batch_rejects_mixed_class_schema() -> None:
    """A bundle with noncanonical class order is rejected before inference."""
    bundle = _bundle()
    bundle["classes"] = list(reversed(CLASSES))
    with pytest.raises(ValueError, match="class order"):
        predict_batch(pd.DataFrame({"flow_a": [1], "flow_b": [2]}), bundle)
