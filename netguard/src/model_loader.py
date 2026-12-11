"""Download and validate the versioned XGBoost model bundle from Hugging Face."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from huggingface_hub import hf_hub_download

from src.features import CLASSES


class ModelLoadError(RuntimeError):
    """Raised when a requested remote prediction model cannot be loaded safely."""


def validate_model_bundle(bundle: Any) -> dict[str, Any]:
    """Validate a NetGuard XGBoost bundle and force CPU-only inference settings."""
    try:
        if not isinstance(bundle, dict):
            raise ValueError("Model artifact must contain a dictionary bundle")
        pipeline = bundle.get("pipeline")
        feature_names = bundle.get("feature_names")
        classes = bundle.get("classes")
        if pipeline is None or not callable(getattr(pipeline, "predict", None)):
            raise ValueError("Model bundle has no usable prediction pipeline")
        if not isinstance(feature_names, list) or not feature_names or not all(isinstance(name, str) for name in feature_names):
            raise ValueError("Model bundle has an invalid feature_names list")
        if classes != list(CLASSES):
            raise ValueError(f"Model classes must match canonical order {list(CLASSES)}")
        estimator = pipeline.named_steps.get("model")
        if estimator is None or not callable(getattr(estimator, "predict_proba", None)):
            raise ValueError("Expected XGBoost model in pipeline step 'model'")
        estimator_classes = np.asarray(getattr(estimator, "classes_", []))
        if not np.array_equal(estimator_classes, np.arange(len(CLASSES))):
            raise ValueError("XGBoost estimator IDs do not match canonical CLASSES order")
        # The serialized estimator was GPU-trained; Streamlit hosting can be CPU-only.
        estimator.set_params(device="cpu", n_jobs=2)
        bundle["feature_names"] = list(feature_names)
        bundle["classes"] = list(classes)
        bundle["model_version"] = str(bundle.get("model_version") or "netguard-xgboost-v1")
        return bundle
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ModelLoadError(f"Could not validate XGBoost model bundle: {exc}") from exc


def download_model_bundle(repo_id: str, filename: str = "xgboost_v1.joblib",
                          revision: str = "main", token: str | None = None,
                          cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Fetch a trusted joblib artifact from HF Hub and validate its bundle schema."""
    if not repo_id or not repo_id.strip():
        raise ValueError("A Hugging Face model repository ID is required")
    if not filename or Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError("HF model filename must be a safe relative repository path")
    if not revision or not revision.strip():
        raise ValueError("HF revision cannot be empty")
    try:
        artifact_path = hf_hub_download(
            repo_id=repo_id.strip(), filename=filename, revision=revision.strip(),
            repo_type="model", token=token or None,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        if not Path(artifact_path).is_file() or Path(artifact_path).stat().st_size == 0:
            raise FileNotFoundError("Hugging Face returned a missing or empty model artifact")
        # Only load joblib artifacts from a repository controlled by the project owner.
        bundle = joblib.load(artifact_path)
        return validate_model_bundle(bundle)
    except Exception as exc:
        if isinstance(exc, (ValueError, ModelLoadError)):
            raise
        raise ModelLoadError(
            f"Could not download/load {filename!r} from HF repo {repo_id!r} at revision {revision!r}: {exc}"
        ) from exc
