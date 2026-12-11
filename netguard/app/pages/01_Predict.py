"""Manual and CSV-batch XGBoost predictions with explicit Supabase write status."""
from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from app.common import get_model_bundle, write_prediction_rows
from src.config import ConfigurationError, load_settings
from src.db import DatabaseError, PartialWriteError
from src.predict import predict_batch


def _manual_form(feature_names: list[str]) -> pd.DataFrame | None:
    """Render a complete flow-feature form and return values after submission."""
    try:
        with st.form("manual_flow_prediction"):
            st.caption("Enter values for the model's complete flow-feature schema. Defaults are zero; replace them with observed flow values.")
            columns = st.columns(3)
            values: dict[str, float] = {}
            for index, name in enumerate(feature_names):
                with columns[index % len(columns)]:
                    values[name] = st.number_input(
                        name, value=0.0, step=1.0, format="%.6f", key=f"manual_feature_{index}",
                    )
            submitted = st.form_submit_button("Predict and log flow", type="primary")
        if submitted:
            return pd.DataFrame([values], columns=feature_names)
        return None
    except Exception as exc:
        raise RuntimeError(f"Could not render the manual flow form: {exc}") from exc


def _csv_frame(upload: Any) -> pd.DataFrame:
    """Read and validate an uploaded CSV as flow rows."""
    try:
        if upload is None:
            raise ValueError("Choose a CSV file before submitting")
        frame = pd.read_csv(BytesIO(upload.getvalue()), low_memory=False)
        if frame.empty:
            raise ValueError("Uploaded CSV contains no flow rows")
        return frame
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Could not read uploaded CSV: {exc}") from exc


def _show_results(input_frame: pd.DataFrame, bundle: dict[str, Any],
                  settings: Any, source: str) -> None:
    """Predict, attempt every database write, and make failures visible."""
    try:
        with st.spinner("Running XGBoost inference and saving predictions…"):
            result = predict_batch(input_frame, bundle)
            persisted_recent: list[dict[str, Any]] = []
            try:
                persisted_recent = write_prediction_rows(settings, bundle, input_frame, result, source)
                st.success(f"Saved {len(input_frame):,} prediction(s) to Supabase.")
            except PartialWriteError as exc:
                persisted_recent = exc.recent_rows
                st.error(
                    f"Database write was partial: {exc.inserted_count:,} of {len(input_frame):,} "
                    f"prediction(s) were confirmed in Supabase. Do not treat the remainder as saved. Details: {exc}"
                )
            except (DatabaseError, ConfigurationError, ValueError) as exc:
                st.warning(
                    f"Prediction completed, but no database confirmation was received: {exc}. "
                    "These results are not guaranteed to be persisted. Configure Supabase and retry if logging is required."
                )
        if persisted_recent:
            st.session_state["netguard_recent_prediction_ids"] = persisted_recent
        st.subheader("Prediction results")
        st.write(f"Rows predicted: {len(result):,} · Model: {bundle['model_version']}")
        st.dataframe(result.head(100), use_container_width=True)
        if len(result) > 100:
            st.caption("Showing the first 100 rows. Download contains every computed result.")
        download = input_frame.reset_index(drop=True).join(result.reset_index(drop=True).drop(columns=["model_version"]))
        st.download_button(
            "Download all prediction results (CSV)",
            data=download.to_csv(index=False).encode("utf-8"),
            file_name="netguard_predictions.csv", mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")


st.title("Predict")
try:
    settings = load_settings()
    bundle = get_model_bundle(settings)
except Exception as exc:
    st.error(f"Could not load the XGBoost model: {exc}")
    st.info("Configure HF_REPO_ID and, for a private repository, HF_TOKEN in .env or Streamlit secrets.")
    st.stop()

mode = st.radio("Input mode", ("Manual flow form", "Upload CSV"), horizontal=True)
if mode == "Manual flow form":
    submitted_frame = _manual_form(bundle["feature_names"])
    if submitted_frame is not None:
        _show_results(submitted_frame, bundle, settings, "manual_form")
else:
    uploaded = st.file_uploader("Upload a flow CSV", type=["csv"])
    st.caption("CSV must contain all trained XGBoost feature columns. An optional Label column is ignored.")
    if st.button("Predict uploaded flows", type="primary", disabled=uploaded is None):
        try:
            input_frame = _csv_frame(uploaded)
            _show_results(input_frame, bundle, settings, "csv_upload")
        except Exception as exc:
            st.error(str(exc))
