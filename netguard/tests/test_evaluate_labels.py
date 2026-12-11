"""Tests for canonical string-label handling across model evaluators."""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import canonicalize_labels, evaluate_predictions
from src.features import CLASSES


def test_canonicalize_string_class_names() -> None:
    """Canonical class-name labels remain unchanged and in their input order."""
    assert canonicalize_labels(list(CLASSES)).tolist() == list(CLASSES)


def test_canonicalize_numeric_class_ids_by_class_order() -> None:
    """Integer model outputs map to the corresponding CLASSES entries."""
    assert canonicalize_labels(np.arange(len(CLASSES))).tolist() == list(CLASSES)


def test_canonicalize_mixed_names_and_numeric_ids() -> None:
    """Mixed input maps IDs by CLASSES rather than stringifying the numbers."""
    values: list[object] = [0, "DoS", 2.0, "PortScan", 4]
    assert canonicalize_labels(values).tolist() == list(CLASSES)


def test_numeric_and_string_evaluation_are_equivalent() -> None:
    """Numeric estimator IDs produce the same metrics as canonical class names."""
    probabilities = np.eye(len(CLASSES), dtype=float)
    text_metrics = evaluate_predictions(np.asarray(CLASSES), np.asarray(CLASSES), probabilities)
    id_metrics = evaluate_predictions(np.arange(len(CLASSES)), np.arange(len(CLASSES)), probabilities)
    assert id_metrics == text_metrics


def test_unknown_string_is_not_treated_as_an_id() -> None:
    """Digit-like or unknown strings are not blindly coerced to numeric IDs."""
    with pytest.raises(ValueError, match="Unknown class label"):
        canonicalize_labels(["0"])


def test_out_of_range_numeric_id_is_rejected() -> None:
    """Numeric IDs outside the canonical class index range fail clearly."""
    with pytest.raises(ValueError, match="out of range"):
        canonicalize_labels([len(CLASSES)])
