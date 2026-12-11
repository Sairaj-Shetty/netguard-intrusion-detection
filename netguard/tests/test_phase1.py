"""Tests for CIC-IDS2017 label normalization and input validation."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "01_download.py"
SPEC = importlib.util.spec_from_file_location("netguard_phase1_download", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Could not load phase-one module from {SCRIPT}")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("BENIGN", "BENIGN"),
        ("DoS Hulk", "DoS"),
        ("DDoS", "DoS"),
        ("Heartbleed", "DoS"),
        ("FTP-Patator", "BruteForce"),
        ("SSH Patator", "BruteForce"),
        ("PortScan", "PortScan"),
        ("Infiltration", "Other"),
    ],
)
def test_normalize_label(source: str, expected: str) -> None:
    """Known CIC-IDS2017 labels map to the defined five-class ontology."""
    assert MODULE.normalize_label(source) == expected


def test_empty_label_rejected() -> None:
    """Missing target labels must not silently enter the dataset."""
    with pytest.raises(ValueError, match="empty attack label"):
        MODULE.normalize_label("  ")
