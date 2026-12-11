"""Supabase prediction, feedback and analytics operations for NetGuard."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping
from uuid import UUID

from src.config import Settings, require_supabase_settings
from src.features import CLASSES

PREDICTION_RETURN_FIELDS = "id,created_at,predicted_label,confidence,model_version,source"


class DatabaseError(RuntimeError):
    """Raised for a database failure that must be surfaced to the app user."""


class PartialWriteError(DatabaseError):
    """Database write failed after some prediction rows were already inserted."""

    def __init__(self, message: str, inserted_count: int, recent_rows: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.inserted_count = inserted_count
        self.recent_rows = recent_rows


def create_supabase_client(settings: Settings) -> Any:
    """Create a server-side Supabase client from configured secrets."""
    try:
        url, key = require_supabase_settings(settings)
        from supabase import create_client
        return create_client(url, key)
    except Exception as exc:
        if isinstance(exc, (ValueError, DatabaseError)):
            raise
        raise DatabaseError(f"Could not initialize Supabase client: {exc}") from exc


def _validate_prediction_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and JSON-normalize one prediction record before inserting."""
    required = {"features", "predicted_label", "confidence", "model_version", "source"}
    missing = required - set(record)
    if missing:
        raise ValueError(f"Prediction record is missing fields: {sorted(missing)}")
    label = record["predicted_label"]
    if not isinstance(label, str) or label not in CLASSES:
        raise ValueError(f"predicted_label must be one of {list(CLASSES)}")
    confidence = record["confidence"]
    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be numeric") from exc
    if not math.isfinite(confidence_value) or not 0.0 <= confidence_value <= 1.0:
        raise ValueError("confidence must be finite and between 0 and 1")
    features = record["features"]
    if not isinstance(features, Mapping) or not features:
        raise ValueError("features must be a non-empty mapping")
    try:
        normalized_features = {str(key): float(value) for key, value in features.items()}
        if not all(math.isfinite(value) for value in normalized_features.values()):
            raise ValueError("features contain non-finite values")
        json.dumps(normalized_features, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"features must contain finite numeric values: {exc}") from exc
    model_version, source = record["model_version"], record["source"]
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if source not in {"manual_form", "csv_upload"}:
        raise ValueError("source must be 'manual_form' or 'csv_upload'")
    return {
        "features": normalized_features,
        "predicted_label": label,
        "confidence": confidence_value,
        "model_version": model_version.strip(),
        "source": source,
    }


def insert_predictions(client: Any, records: Iterable[Mapping[str, Any]],
                       chunk_size: int = 500, retain_recent: int = 50) -> list[dict[str, Any]]:
    """Insert every prediction in bounded chunks and return recent DB IDs.

    A partial failure raises ``PartialWriteError`` with the number inserted and
    recent rows already written so the UI can warn rather than silently drop data.
    """
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(retain_recent, int) or retain_recent < 1:
        raise ValueError("retain_recent must be a positive integer")
    try:
        normalized = [_validate_prediction_record(record) for record in records]
        if not normalized:
            raise ValueError("At least one prediction record is required")
        inserted = 0
        recent: list[dict[str, Any]] = []
        for start in range(0, len(normalized), chunk_size):
            chunk = normalized[start:start + chunk_size]
            try:
                response = client.table("predictions").insert(chunk).execute()
                returned = getattr(response, "data", None)
                if not isinstance(returned, list) or len(returned) != len(chunk):
                    raise DatabaseError("Supabase did not confirm all inserted prediction rows")
                inserted += len(returned)
                recent.extend(dict(row) for row in returned)
                recent = recent[-retain_recent:]
            except Exception as exc:
                raise PartialWriteError(
                    f"Supabase prediction write failed after {inserted} of {len(normalized)} rows: {exc}",
                    inserted_count=inserted, recent_rows=recent,
                ) from exc
        return recent
    except (ValueError, PartialWriteError):
        raise
    except Exception as exc:
        raise DatabaseError(f"Could not insert predictions: {exc}") from exc


def fetch_recent_predictions(client: Any, limit: int = 25) -> list[dict[str, Any]]:
    """Fetch recent prediction rows to associate feedback with stored IDs."""
    if not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    try:
        response = (client.table("predictions")
                    .select(PREDICTION_RETURN_FIELDS)
                    .order("created_at", desc=True)
                    .limit(limit)
                    .execute())
        rows = getattr(response, "data", None)
        if not isinstance(rows, list):
            raise DatabaseError("Supabase returned an invalid recent-predictions response")
        return [dict(row) for row in rows]
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise DatabaseError(f"Could not fetch recent predictions: {exc}") from exc


def insert_feedback(client: Any, prediction_id: str, is_correct: bool,
                    comment: str | None = None) -> dict[str, Any]:
    """Insert explicit user feedback for an existing prediction UUID."""
    try:
        try:
            normalized_id = str(UUID(str(prediction_id)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("prediction_id must be a valid UUID") from exc
        if not isinstance(is_correct, bool):
            raise TypeError("is_correct must be a boolean")
        cleaned_comment = (comment or "").strip()
        if len(cleaned_comment) > 2000:
            raise ValueError("comment cannot exceed 2000 characters")
        response = client.table("feedback").insert({
            "prediction_id": normalized_id,
            "is_correct": is_correct,
            "comment": cleaned_comment or None,
        }).execute()
        rows = getattr(response, "data", None)
        if not isinstance(rows, list) or len(rows) != 1:
            raise DatabaseError("Supabase did not confirm the feedback insert")
        return dict(rows[0])
    except (TypeError, ValueError, DatabaseError):
        raise
    except Exception as exc:
        raise DatabaseError(f"Could not insert feedback: {exc}") from exc


def fetch_analytics_rows(client: Any, start: datetime, end: datetime,
                         page_size: int = 1000, max_rows: int = 50000) -> tuple[list[dict[str, Any]], bool]:
    """Fetch prediction summaries in a date interval, returning rows and truncation flag."""
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Analytics date bounds must be timezone-aware")
    if start >= end:
        raise ValueError("Analytics start must be earlier than end")
    if not isinstance(page_size, int) or page_size < 1 or not isinstance(max_rows, int) or max_rows < page_size:
        raise ValueError("Invalid analytics page_size/max_rows")
    start_utc = start.astimezone(timezone.utc).isoformat()
    end_utc = end.astimezone(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    try:
        while len(rows) < max_rows:
            page_end = min(len(rows) + page_size, max_rows) - 1
            response = (client.table("predictions")
                        .select("created_at,predicted_label,model_version")
                        .gte("created_at", start_utc)
                        .lt("created_at", end_utc)
                        .order("created_at")
                        .range(len(rows), page_end)
                        .execute())
            page = getattr(response, "data", None)
            if not isinstance(page, list):
                raise DatabaseError("Supabase returned an invalid analytics response")
            rows.extend(dict(row) for row in page)
            if len(page) < page_size:
                return rows, False
        return rows, True
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise DatabaseError(f"Could not fetch analytics rows: {exc}") from exc
