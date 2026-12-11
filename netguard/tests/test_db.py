"""Offline tests for Supabase row validation and feedback persistence."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from src.db import insert_feedback, insert_predictions


class _Response:
    """Minimal response object compatible with the Supabase client API."""

    def __init__(self, data: list[dict[str, Any]]) -> None:
        self.data = data


class _Table:
    """Fake table builder that captures inserts and supplies returned IDs."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.pending: list[dict[str, Any]] = []

    def insert(self, rows: Any) -> "_Table":
        self.pending = rows if isinstance(rows, list) else [rows]
        return self

    def select(self, _fields: str) -> "_Table":
        return self

    def execute(self) -> _Response:
        if self.name == "predictions":
            return _Response([
                {"id": str(uuid4()), "created_at": "2026-01-01T00:00:00+00:00",
                 "predicted_label": row["predicted_label"], "confidence": row["confidence"],
                 "model_version": row["model_version"], "source": row["source"]}
                for row in self.pending
            ])
        return _Response([{"id": str(uuid4()), **self.pending[0], "created_at": "2026-01-01T00:00:00+00:00"}])


class _Client:
    """Fake client exposing Supabase table(name)."""

    def __init__(self) -> None:
        self.tables: dict[str, _Table] = {}

    def table(self, name: str) -> _Table:
        self.tables[name] = _Table(name)
        return self.tables[name]


def _record() -> dict[str, Any]:
    """Build one valid prediction record for insert tests."""
    return {"features": {"Flow Duration": 120.0}, "predicted_label": "BENIGN",
            "confidence": 0.98, "model_version": "xgb-test-v1", "source": "manual_form"}


def test_insert_predictions_returns_confirmed_rows() -> None:
    """Prediction inserts return database IDs for downstream feedback."""
    client = _Client()
    saved = insert_predictions(client, [_record()])
    assert len(saved) == 1
    assert saved[0]["predicted_label"] == "BENIGN"
    assert client.tables["predictions"].pending[0]["features"] == {"Flow Duration": 120.0}


def test_insert_predictions_rejects_invalid_confidence() -> None:
    """Invalid probabilities cannot be stored as prediction confidence."""
    client = _Client()
    row = _record()
    row["confidence"] = 1.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        insert_predictions(client, [row])


def test_insert_feedback_validates_uuid_and_writes_comment() -> None:
    """Feedback is linked to a valid prediction UUID and preserves comment."""
    client = _Client()
    prediction_id = str(uuid4())
    saved = insert_feedback(client, prediction_id, True, "Correct")
    assert saved["prediction_id"] == prediction_id
    assert saved["is_correct"] is True
    assert saved["comment"] == "Correct"


def test_insert_feedback_rejects_invalid_uuid() -> None:
    """Bad feedback IDs fail before any request is sent."""
    with pytest.raises(ValueError, match="valid UUID"):
        insert_feedback(_Client(), "not-a-uuid", False)
