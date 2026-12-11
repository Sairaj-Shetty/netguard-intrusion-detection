"""Display live, date-bounded prediction analytics read from Supabase."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pandas as pd
import streamlit as st

from app.common import get_database_client
from src.config import ConfigurationError, load_settings
from src.db import DatabaseError, fetch_analytics_rows

st.title("Live Analytics")
st.caption("Charts are computed from prediction records currently stored in Supabase.")
today = date.today()
selection = st.date_input("Date range", value=(today - timedelta(days=29), today))
if not isinstance(selection, (tuple, list)) or len(selection) != 2:
    st.info("Select a start and end date to load analytics.")
    st.stop()
start_day, end_day = selection
if start_day > end_day:
    st.error("Start date must not be later than end date.")
    st.stop()
start = datetime.combine(start_day, time.min, tzinfo=timezone.utc)
end = datetime.combine(end_day + timedelta(days=1), time.min, tzinfo=timezone.utc)

try:
    settings = load_settings()
    client = get_database_client(settings)
    rows, truncated = fetch_analytics_rows(
        client, start, end, page_size=settings.supabase_page_size,
        max_rows=settings.analytics_max_rows,
    )
except (ConfigurationError, DatabaseError, ValueError) as exc:
    st.error(f"Could not read live analytics from Supabase: {exc}")
    st.info("Configure SUPABASE_URL and SUPABASE_KEY in local .env or Streamlit Cloud secrets.")
    st.stop()

if truncated:
    st.warning(
        f"Analytics reached the configured limit of {settings.analytics_max_rows:,} rows. "
        "Counts and charts use the earliest rows returned in this selected interval; narrow the date range for complete counts."
    )
if not rows:
    st.info("No prediction rows were found in this date range.")
    st.stop()

frame = pd.DataFrame(rows)
frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
frame = frame.dropna(subset=["created_at"])
if frame.empty:
    st.warning("Supabase returned records with invalid timestamps; no charts can be drawn.")
    st.stop()

st.metric("Stored predictions in selected range", f"{len(frame):,}")
frame["date"] = frame["created_at"].dt.floor("D")
daily = frame.groupby("date").size().rename("prediction_count").to_frame()
st.subheader("Prediction count over time")
st.bar_chart(daily, x_label="Date (UTC)", y_label="Predictions")

st.subheader("Predicted label distribution")
label_counts = frame["predicted_label"].value_counts().rename_axis("predicted_label").to_frame("count")
st.bar_chart(label_counts, x_label="Predicted label", y_label="Predictions")
st.dataframe(label_counts, use_container_width=True)

st.subheader("Model version breakdown")
version_counts = frame["model_version"].fillna("unknown").value_counts().rename_axis("model_version").to_frame("count")
st.bar_chart(version_counts, x_label="Model version", y_label="Predictions")
st.dataframe(version_counts, use_container_width=True)
