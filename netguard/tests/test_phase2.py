"""Core tests for feature schema validation and evaluation metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate_predictions
from src.features import CLASSES, split_features_target, validate_feature_names


def test_split_features_target_returns_numeric_features() -> None:
    """Feature-target extraction validates schema and preserves feature ordering."""
    x, y, names = split_features_target(pd.DataFrame({"flow_rate": [1, 2], "Label": ["BENIGN", "DoS"]}))
    assert names == ["flow_rate"]
    assert x["flow_rate"].tolist() == [1, 2]
    assert y.tolist() == ["BENIGN", "DoS"]


def test_split_rejects_nonfinite_feature() -> None:
    """NaN/inf values must be cleaned before modeling."""
    with pytest.raises(ValueError, match="null or non-finite"):
        split_features_target(pd.DataFrame({"flow_rate": [np.inf], "Label": ["BENIGN"]}))


def test_feature_schema_mismatch_is_actionable() -> None:
    """Feature-name/order mismatch is surfaced to the caller."""
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_feature_names(["b", "a"], ["a", "b"])


def test_metrics_report_benign_false_positive_rate() -> None:
    """Benign FPR is false benign-to-attack classifications / all benign rows."""
    labels = np.asarray(CLASSES)
    probability = np.eye(len(CLASSES))
    result = evaluate_predictions(labels, labels.copy(), probability)
    assert result["macro_average_precision_pr_auc"] == 1.0
    assert result["benign_false_positive_rate"] == 0.0
    assert result["support"]["BENIGN"] == 1
