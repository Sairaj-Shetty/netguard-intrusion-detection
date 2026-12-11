"""Input validation and chunked inference for the deployed XGBoost model."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluate import canonicalize_labels
from src.features import CLASSES


def prepare_features(frame: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Validate, reorder and numerically coerce a flow table to model schema."""
    try:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Prediction input must be a pandas DataFrame")
        if frame.empty:
            raise ValueError("Prediction input contains no rows")
        if not feature_names or len(set(feature_names)) != len(feature_names):
            raise ValueError("Model feature schema is empty or contains duplicate names")
        supplied = frame.drop(columns=["Label"], errors="ignore")
        missing = [name for name in feature_names if name not in supplied.columns]
        if missing:
            preview = missing[:8]
            raise ValueError(f"Input is missing {len(missing)} required feature(s): {preview}")
        ordered = supplied.loc[:, feature_names].copy()
        for column in feature_names:
            ordered[column] = pd.to_numeric(ordered[column], errors="coerce")
        values = ordered.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("Prediction features contain missing, nonnumeric, or non-finite values")
        return ordered
    except Exception as exc:
        if isinstance(exc, (TypeError, ValueError)):
            raise
        raise RuntimeError(f"Could not prepare prediction features: {exc}") from exc


def predict_batch(frame: pd.DataFrame, model_bundle: dict[str, Any],
                  batch_size: int = 2048) -> pd.DataFrame:
    """Return canonical labels, confidence and per-class probabilities in input order."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    try:
        if not isinstance(model_bundle, dict) or "pipeline" not in model_bundle:
            raise ValueError("A validated model bundle is required")
        pipeline = model_bundle["pipeline"]
        feature_names = model_bundle.get("feature_names")
        if not isinstance(feature_names, list):
            raise ValueError("Model bundle has no feature schema")
        if model_bundle.get("classes") != list(CLASSES):
            raise ValueError("Model bundle class order does not match canonical CLASSES")
        features = prepare_features(frame, feature_names)
        labels: list[np.ndarray] = []
        probability_parts: list[np.ndarray] = []
        for start in range(0, len(features), batch_size):
            batch = features.iloc[start:start + batch_size]
            raw_labels = pipeline.predict(batch)
            probabilities = np.asarray(pipeline.predict_proba(batch), dtype=np.float64)
            if probabilities.shape != (len(batch), len(CLASSES)):
                raise ValueError(f"Model returned invalid probability shape {probabilities.shape}")
            if not np.isfinite(probabilities).all():
                raise ValueError("Model returned non-finite probabilities")
            row_sums = probabilities.sum(axis=1)
            if not np.allclose(row_sums, 1.0, rtol=1e-5, atol=1e-6):
                raise ValueError("Model probability rows are not normalized")
            canonical_labels = canonicalize_labels(raw_labels)
            probability_labels = canonicalize_labels(np.argmax(probabilities, axis=1))
            if not np.array_equal(canonical_labels, probability_labels):
                raise ValueError("XGBoost class predictions do not match its probability argmax")
            labels.append(canonical_labels)
            probability_parts.append(probabilities)
        predicted_labels = np.concatenate(labels)
        probabilities = np.concatenate(probability_parts, axis=0)
        results = pd.DataFrame({
            "predicted_label": predicted_labels,
            "confidence": probabilities.max(axis=1),
        }, index=features.index)
        for class_index, class_name in enumerate(CLASSES):
            results[f"probability_{class_name}"] = probabilities[:, class_index]
        results["model_version"] = str(model_bundle.get("model_version", "netguard-xgboost-v1"))
        return results
    except Exception as exc:
        if isinstance(exc, (TypeError, ValueError)):
            raise
        raise RuntimeError(f"Batch prediction failed: {exc}") from exc
