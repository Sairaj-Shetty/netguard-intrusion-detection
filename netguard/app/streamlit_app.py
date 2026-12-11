"""NetGuard multipage Streamlit entry point."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="NetGuard", page_icon="🛡️", layout="wide")

from app.common import get_model_bundle
from src.config import ConfigurationError, load_settings
from src.model_loader import ModelLoadError

st.title("🛡️ NetGuard")
st.caption("Network intrusion detection powered by the versioned XGBoost model.")

try:
    settings = load_settings()
    bundle = get_model_bundle(settings)
    st.success(f"Model ready · {bundle['model_version']} · {len(bundle['feature_names'])} flow features")
except (ConfigurationError, ModelLoadError, FileNotFoundError, ValueError) as exc:
    st.error(f"NetGuard model is not ready: {exc}")
    st.info(
        "Configure HF_REPO_ID (and HF_TOKEN for a private model repository) in netguard/.env "
        "or Streamlit Cloud secrets, then rerun the app. Store the XGBoost joblib bundle in that HF repository."
    )
    st.stop()

st.markdown(
    "Use **Predict** for a single flow or CSV batch, **Feedback** to label a recent stored prediction, "
    "and **Live Analytics** to review persisted prediction activity. Predictions are written to Supabase; "
    "if credentials or a database write are unavailable, the relevant page displays a warning."
)
st.caption("The CNN is not used for deployed predictions. Database and Hugging Face credentials stay server-side.")
