"""Shared validation and feature/target extraction utilities."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

LABEL_COLUMN = "Label"
CLASSES: tuple[str, ...] = ("BENIGN", "DoS", "BruteForce", "PortScan", "Other")


def validate_frame(frame: pd.DataFrame) -> None:
    """Validate a non-empty dataset containing numeric features and Label."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("Dataset is empty")
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(f"Required target column {LABEL_COLUMN!r} is missing")
    if len(frame.columns) < 2:
        raise ValueError("Dataset must contain at least one feature and the target")
    if frame[LABEL_COLUMN].isna().any():
        raise ValueError("Target labels cannot contain null values")


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return finite numeric feature matrix, validated target, and feature names."""
    try:
        validate_frame(frame)
        features = frame.drop(columns=[LABEL_COLUMN]).copy()
        for column in features.columns:
            features[column] = pd.to_numeric(features[column], errors="raise")
        features = features.replace([np.inf, -np.inf], np.nan)
        if features.isna().any().any():
            raise ValueError("Features contain null or non-finite values; clean data before training")
        labels = frame[LABEL_COLUMN].astype(str)
        unexpected = sorted(set(labels) - set(CLASSES))
        if unexpected:
            raise ValueError(f"Unexpected labels {unexpected}; expected classes are {list(CLASSES)}")
        return features, labels, list(features.columns)
    except Exception as exc:
        if isinstance(exc, (TypeError, ValueError)):
            raise
        raise RuntimeError(f"Could not prepare feature matrix: {exc}") from exc


def validate_feature_names(actual: Sequence[str], expected: Sequence[str]) -> None:
    """Raise a clear error when prediction input does not match training schema."""
    if list(actual) != list(expected):
        raise ValueError(f"Feature schema mismatch. Expected {list(expected)}, got {list(actual)}")
