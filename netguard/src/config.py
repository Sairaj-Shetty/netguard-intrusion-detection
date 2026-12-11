"""Secure configuration loading for local NetGuard and Streamlit Cloud."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE entries without interpolation or shell execution."""
    try:
        if not path.exists():
            return {}
        if not path.is_file():
            raise ConfigurationError(f"Environment path is not a file: {path}")
        values: dict[str, str] = {}
        for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            if "=" not in line:
                raise ConfigurationError(f"Invalid .env entry at line {line_number}: expected KEY=VALUE")
            name, value = line.split("=", 1)
            name, value = name.strip(), value.strip()
            if not name or not name.replace("_", "").isalnum() or name[0].isdigit():
                raise ConfigurationError(f"Invalid environment variable name at line {line_number}")
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            values[name] = value
        return values
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(f"Could not read environment file {path}: {exc}") from exc


def _streamlit_secrets() -> Mapping[str, object]:
    """Return Streamlit secrets when available, without requiring them locally."""
    try:
        import streamlit as st
        return dict(st.secrets)
    except Exception:
        return {}

def _resolve_value(name: str, env_values: Mapping[str, str], secrets: Mapping[str, object]) -> str | None:
    """Resolve one value in environment, Streamlit secrets, then .env order."""
    candidates: list[object] = [os.environ.get(name), secrets.get(name), env_values.get(name)]
    for candidate in candidates:
        if candidate is not None:
            value = str(candidate).strip()
            if value:
                return value
    return None


@dataclass(frozen=True)
class Settings:
    """Non-logging configuration values; secret fields must stay server-side."""

    supabase_url: str | None
    supabase_key: str | None
    hf_repo_id: str | None
    hf_token: str | None
    hf_revision: str
    hf_model_filename: str
    supabase_page_size: int = 1000
    analytics_max_rows: int = 50000


def load_settings(env_path: Path | None = None,
                  secrets: Mapping[str, object] | None = None) -> Settings:
    """Load local .env/environment or Streamlit Cloud secrets safely."""
    try:
        resolved_env_path = env_path or Path(__file__).resolve().parents[1] / ".env"
        env_values = parse_env_file(resolved_env_path)
        secret_values = secrets if secrets is not None else _streamlit_secrets()

        raw_page_size = _resolve_value("SUPABASE_PAGE_SIZE", env_values, secret_values) or "1000"
        raw_max_rows = _resolve_value("ANALYTICS_MAX_ROWS", env_values, secret_values) or "50000"
        try:
            page_size, max_rows = int(raw_page_size), int(raw_max_rows)
        except ValueError as exc:
            raise ConfigurationError("SUPABASE_PAGE_SIZE and ANALYTICS_MAX_ROWS must be integers") from exc
        if not 1 <= page_size <= 5000:
            raise ConfigurationError("SUPABASE_PAGE_SIZE must be between 1 and 5000")
        if max_rows < page_size:
            raise ConfigurationError("ANALYTICS_MAX_ROWS must be at least SUPABASE_PAGE_SIZE")

        return Settings(
            supabase_url=_resolve_value("SUPABASE_URL", env_values, secret_values),
            supabase_key=_resolve_value("SUPABASE_KEY", env_values, secret_values),
            hf_repo_id=_resolve_value("HF_REPO_ID", env_values, secret_values),
            hf_token=_resolve_value("HF_TOKEN", env_values, secret_values),
            hf_revision=_resolve_value("HF_REVISION", env_values, secret_values) or "main",
            hf_model_filename=_resolve_value("HF_MODEL_FILENAME", env_values, secret_values) or "xgboost_v1.joblib",
            supabase_page_size=page_size,
            analytics_max_rows=max_rows,
        )
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(f"Could not load NetGuard configuration: {exc}") from exc


def require_hf_repo(settings: Settings) -> str:
    """Return configured Hugging Face repo ID or raise an actionable error."""
    if not settings.hf_repo_id:
        raise ConfigurationError("Set HF_REPO_ID in netguard/.env or Streamlit secrets")
    return settings.hf_repo_id


def require_supabase_settings(settings: Settings) -> tuple[str, str]:
    """Validate and return Supabase URL and server-side key."""
    if not settings.supabase_url or not settings.supabase_key:
        raise ConfigurationError("Set SUPABASE_URL and SUPABASE_KEY in netguard/.env or Streamlit secrets")
    parsed = urlparse(settings.supabase_url)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ConfigurationError("SUPABASE_URL must be a valid http(s) URL")
    return settings.supabase_url.rstrip("/"), settings.supabase_key
