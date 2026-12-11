"""Tests for secure local/Streamlit configuration resolution."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ConfigurationError, load_settings, parse_env_file, require_supabase_settings


def test_parse_env_file_reads_quotes_and_comments(tmp_path: Path) -> None:
    """The local parser handles simple KEY=VALUE dotenv syntax safely."""
    path = tmp_path / ".env"
    path.write_text('# comment\nHF_REPO_ID="owner/models"\nHF_TOKEN=read-token\n', encoding="utf-8")
    assert parse_env_file(path) == {"HF_REPO_ID": "owner/models", "HF_TOKEN": "read-token"}


def test_load_settings_prefers_environment_and_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """OS environment overrides Streamlit secrets, which override .env values."""
    path = tmp_path / ".env"
    path.write_text("HF_REPO_ID=file/repo\nSUPABASE_URL=https://file.supabase.co\n", encoding="utf-8")
    monkeypatch.setenv("HF_REPO_ID", "environment/repo")
    settings = load_settings(path, secrets={"HF_REPO_ID": "secret/repo", "SUPABASE_KEY": "key"})
    assert settings.hf_repo_id == "environment/repo"
    assert settings.supabase_url == "https://file.supabase.co"
    assert settings.supabase_key == "key"


def test_supabase_settings_require_url_and_key() -> None:
    """Missing database credentials fail with an actionable message."""
    settings = load_settings(env_path=Path("/path/that/does/not/exist"), secrets={})
    with pytest.raises(ConfigurationError, match="SUPABASE_URL and SUPABASE_KEY"):
        require_supabase_settings(settings)


def test_invalid_env_line_rejected(tmp_path: Path) -> None:
    """Malformed dotenv content is not executed or silently ignored."""
    path = tmp_path / ".env"
    path.write_text("not-a-valid-assignment\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid .env entry"):
        parse_env_file(path)
