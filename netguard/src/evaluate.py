"""Honest multiclass classification metrics and plots."""
from __future__ import annotations

from numbers import Integral, Real
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve)
from sklearn.preprocessing import label_binarize

from src.features import CLASSES


def canonicalize_labels(values: Sequence[Any] | np.ndarray,
                        classes: Sequence[str] = CLASSES) -> np.ndarray:
    """Normalize label names and integer class IDs to canonical class-name strings.

    Integer IDs map by their position in ``classes`` (for NetGuard, 0 is
    BENIGN, 1 is DoS, and so on). Integral floats are accepted as numeric IDs;
    booleans, fractional IDs, unknown strings, and out-of-range IDs are rejected.
    """
    try:
        if isinstance(values, (str, bytes)):
            raise TypeError("Labels must be a one-dimensional sequence, not a single string")
        class_names = tuple(classes)
        if not class_names or len(set(class_names)) != len(class_names):
            raise ValueError("classes must contain unique class names")
        normalized: list[str] = []
        for value in values:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError("Boolean values are not valid class labels or class IDs")
            if isinstance(value, str):
                if value not in class_names:
                    raise ValueError(f"Unknown class label {value!r}; expected one of {list(class_names)}")
                normalized.append(value)
                continue
            if isinstance(value, Integral):
                class_id = int(value)
            elif isinstance(value, Real) and np.isfinite(value) and float(value).is_integer():
                class_id = int(value)
            else:
                raise TypeError(f"Unsupported label value {value!r} ({type(value).__name__})")
            if class_id < 0 or class_id >= len(class_names):
                raise ValueError(f"Class ID {class_id} is out of range for {len(class_names)} classes")
            normalized.append(class_names[class_id])
        if not normalized:
            raise ValueError("Labels cannot be empty")
        return np.asarray(normalized, dtype=str)
    except Exception as exc:
        if isinstance(exc, (TypeError, ValueError)):
            raise
        raise RuntimeError(f"Could not canonicalize labels: {exc}") from exc


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Compute per-class metrics, macro PR-AUC, and benign false-positive rate."""
    try:
        if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASSES):
            raise ValueError(f"Expected probability array with {len(CLASSES)} class columns")
        if len(y_true) == 0 or len(y_pred) != len(y_true) or len(probabilities) != len(y_true):
            raise ValueError("Truth, predictions, and probabilities must have equal nonzero lengths")
        if not np.isfinite(probabilities).all():
            raise ValueError("Probabilities contain non-finite values")
        canonical_true = canonicalize_labels(y_true)
        canonical_pred = canonicalize_labels(y_pred)
        truth_bin = label_binarize(canonical_true, classes=list(CLASSES))
        pr_auc = float(average_precision_score(truth_bin, probabilities, average="macro"))
        report = classification_report(canonical_true, canonical_pred, labels=list(CLASSES), target_names=list(CLASSES),
                                       output_dict=True, zero_division=0)
        matrix = confusion_matrix(canonical_true, canonical_pred, labels=list(CLASSES))
        benign_index = CLASSES.index("BENIGN")
        benign_total = int(matrix[benign_index].sum())
        benign_false_positive = int(benign_total - matrix[benign_index, benign_index])
        benign_fpr = float(benign_false_positive / benign_total) if benign_total else 0.0
        return {
            "class_order": list(CLASSES), "per_class": {name: report[name] for name in CLASSES},
            "macro_average_precision_pr_auc": pr_auc,
            "benign_false_positive_rate": benign_fpr,
            "confusion_matrix": matrix.tolist(),
            "support": {name: int(report[name]["support"]) for name in CLASSES},
        }
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise RuntimeError(f"Evaluation failed: {exc}") from exc


def save_confusion_matrix(metrics: dict[str, Any], path: Path, title: str) -> None:
    """Save confusion matrix as a labeled heatmap image."""
    try:
        matrix = np.asarray(metrics["confusion_matrix"])
        if matrix.shape != (len(CLASSES), len(CLASSES)):
            raise ValueError("Confusion matrix shape does not match class list")
        path.parent.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(8, 6))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)),
                 xticklabels=CLASSES, yticklabels=CLASSES, xlabel="Predicted", ylabel="Actual", title=title)
        plt.setp(axis.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center")
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(path, dpi=160)
        plt.close(figure)
    except Exception as exc:
        raise RuntimeError(f"Could not save confusion matrix {path}: {exc}") from exc