"""Submit user feedback for a recent prediction stored in Supabase."""
from __future__ import annotations

import streamlit as st

from app.common import get_database_client
from src.config import ConfigurationError, load_settings
from src.db import DatabaseError, fetch_recent_predictions, insert_feedback

st.title("Feedback")
st.caption("Feedback is linked to the selected prediction UUID in Supabase.")

try:
    settings = load_settings()
    client = get_database_client(settings)
    predictions = fetch_recent_predictions(client, limit=25)
except (ConfigurationError, DatabaseError, ValueError) as exc:
    st.error(f"Could not load recent predictions: {exc}")
    st.info("Configure SUPABASE_URL and SUPABASE_KEY in local .env or Streamlit Cloud secrets.")
    st.stop()

if not predictions:
    st.info("No stored predictions are available yet. Run a prediction first.")
    st.stop()

options = {str(row["id"]): row for row in predictions if row.get("id")}
if not options:
    st.warning("Supabase returned predictions without IDs; feedback cannot be safely attached.")
    st.stop()

def _label(prediction_id: str) -> str:
    """Format a recent prediction for selection without exposing feature payloads."""
    row = options[prediction_id]
    return (f"{row.get('created_at', 'unknown time')} · {row.get('predicted_label', 'unknown')} · "
            f"confidence {float(row.get('confidence', 0.0)):.3f} · {str(prediction_id)[:8]}")

selected_id = st.selectbox("Select one of the 25 most recent predictions", list(options), format_func=_label)
selected = options[selected_id]
st.write(f"**Prediction:** {selected.get('predicted_label')}  ·  **Model:** {selected.get('model_version')}  ·  **Source:** {selected.get('source')}")

with st.form("prediction_feedback"):
    correctness = st.radio("Was this prediction correct?", ("👍 Yes, correct", "👎 No, incorrect"), horizontal=True)
    comment = st.text_area("Optional comment", max_chars=2000)
    submitted = st.form_submit_button("Save feedback", type="primary")

if submitted:
    try:
        saved = insert_feedback(client, selected_id, is_correct=correctness.startswith("👍"), comment=comment)
        st.success(f"Feedback saved (record {str(saved.get('id', 'created'))[:8]}).")
    except (DatabaseError, ValueError, TypeError) as exc:
        st.error(f"Feedback was not confirmed by Supabase: {exc}")
