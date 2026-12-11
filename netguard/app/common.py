"""Shared Streamlit configuration, cached services and prediction persistence."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, load_settings, require_hf_repo
from src.db import (DatabaseError, PartialWriteError, create_supabase_client,
                    insert_predictions)
from src.model_loader import download_model_bundle
from src.predict import prepare_features, predict_batch


@st.cache_resource(show_spinner="Downloading and validating the XGBoost model from Hugging Face Hub…")
def _cached_model(repo_id: str, filename: str, revision: str, token: str | None) -> dict[str, Any]:
    """Cache one validated versioned XGBoost model bundle for the app process."""
    return download_model_bundle(repo_id, filename=filename, revision=revision, token=token)


@st.cache_resource(show_spinner=False)
def _cached_supabase(url: str, key: str) -> Any:
    """Cache a server-side Supabase client without displaying its credentials."""
    settings = Settings(url, key, None, None, "main", "xgboost_v1.joblib")
    return create_supabase_client(settings)


def get_model_bundle(settings: Settings | None = None) -> dict[str, Any]:
    """Load the HF model through Streamlit's process-wide resource cache."""
    current = settings or load_settings()
    repo_id = require_hf_repo(current)
    return _cached_model(repo_id, current.hf_model_filename, current.hf_revision, current.hf_token)


def get_database_client(settings: Settings | None = None) -> Any:
    """Return a cached Supabase client or a clear configuration/database error."""
    current = settings or load_settings()
    from src.config import require_supabase_settings
    url, key = require_supabase_settings(current)
    return _cached_supabase(url, key)


def write_prediction_rows(settings: Settings, bundle: dict[str, Any],
                          input_frame: Any, result_frame: Any, source: str) -> list[dict[str, Any]]:
    """Persist every prediction; propagate full or partial failures for UI warnings."""
    try:
        if source not in {"manual_form", "csv_upload"}:
            raise ValueError("source must be 'manual_form' or 'csv_upload'")
        features = prepare_features(input_frame, bundle["feature_names"])
        if len(features) != len(result_frame):
            raise ValueError("Input and prediction result row counts do not match")
        records: list[dict[str, Any]] = []
        model_version = str(bundle.get("model_version", "netguard-xgboost-v1"))
        for position in range(len(features)):
            row_features = {name: float(value) for name, value in features.iloc[position].items()}
            prediction = result_frame.iloc[position]
            records.append({
                "features": row_features,
                "predicted_label": str(prediction["predicted_label"]),
                "confidence": float(prediction["confidence"]),
                "model_version": model_version,
                "source": source,
            })
        client = get_database_client(settings)
        return insert_predictions(client, records, retain_recent=50)
    except (DatabaseError, PartialWriteError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(f"Could not persist prediction results: {exc}") from exc


def predict_and_log(settings: Settings, bundle: dict[str, Any], input_frame: Any,
                    source: str) -> tuple[Any, list[dict[str, Any]]]:
    """Run validated XGBoost inference and persist each row, returning results/IDs."""
    result_frame = predict_batch(input_frame, bundle)
    stored = write_prediction_rows(settings, bundle, input_frame, result_frame, source)
    return result_frame, stored
