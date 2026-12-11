#!/usr/bin/env python3
"""Acquire CIC-IDS2017 CSVs, merge them, clean labels, and produce phase-one EDA."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

LOGGER = logging.getLogger("netguard.phase1")
LABEL_COLUMN_CANDIDATES = ("Label", "label", " Label", " Label ")


def normalize_label(value: object) -> str:
    """Map CIC-IDS2017 attack labels into the required five classes."""
    label = str(value).strip().upper().replace("_", " ").replace("-", " ")
    if not label or label in {"NAN", "NONE"}:
        raise ValueError("Encountered an empty attack label")
    if label == "BENIGN":
        return "BENIGN"
    if "DOS" in label or "DDOS" in label or "HEARTBLEED" in label:
        return "DoS"
    if any(term in label for term in ("FTP PATATOR", "SSH PATATOR", "BRUTE FORCE", "BRUTEFORCE")):
        return "BruteForce"
    if "PORTSCAN" in label or "PORT SCAN" in label:
        return "PortScan"
    return "Other"


def download_archive(url: str, destination: Path) -> None:
    """Download a dataset archive to destination with actionable errors."""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "NetGuard/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as output:
            shutil.copyfileobj(response, output)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download dataset from {url}: {exc}") from exc


def discover_csvs(directory: Path) -> list[Path]:
    """Recursively find flow CSV files, excluding unrelated CSVs without a label later."""
    files = sorted(path for path in directory.rglob("*.csv") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No CSV files found under {directory}")
    return files


def load_csv(path: Path) -> pd.DataFrame:
    """Load one CIC flow CSV robustly, preserving malformed values for cleaning."""
    try:
        return pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    except Exception as exc:
        raise RuntimeError(f"Failed reading {path}: {exc}") from exc


def locate_label_column(columns: Iterable[object], path: Path) -> str:
    """Find and normalize the dataset label-column name."""
    names = {str(column).strip().lower(): str(column) for column in columns}
    if "label" not in names:
        raise ValueError(f"No Label column found in {path}; columns include {list(columns)[:8]}")
    return names["label"]


def clean_and_merge(paths: list[Path]) -> tuple[pd.DataFrame, dict[str, object]]:
    """Read and clean files; return numeric features plus normalized class label."""
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = load_csv(path)
        frame.columns = [str(column).strip() for column in frame.columns]
        label_col = locate_label_column(frame.columns, path)
        labels = frame.pop(label_col)
        frame["Label"] = labels.map(normalize_label)
        # CIC files contain spaces/BOMs and some non-numeric ancillary columns.
        for column in frame.columns:
            if column != "Label":
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.replace([float("inf"), float("-inf")], pd.NA)
        feature_columns = [column for column in frame.columns if column != "Label"]
        frame = frame.dropna(subset=feature_columns, how="all")
        frame = frame.dropna(subset=["Label"])
        frames.append(frame)
        LOGGER.info("Loaded %s: %s rows", path.name, len(frame))
    combined = pd.concat(frames, ignore_index=True, sort=False)
    before = len(combined)
    combined = combined.drop_duplicates(ignore_index=True)
    duplicate_count = before - len(combined)
    feature_columns = [column for column in combined.columns if column != "Label"]
    # Replace remaining non-finite/missing feature values with finite per-column medians.
    combined[feature_columns] = combined[feature_columns].replace([float("inf"), float("-inf")], pd.NA)
    for column in feature_columns:
        combined[column] = pd.to_numeric(combined[column], errors="coerce")
        median = combined[column].median()
        combined[column] = combined[column].fillna(0 if pd.isna(median) else median)
    combined = combined.drop_duplicates(ignore_index=True)
    metadata: dict[str, object] = {
        "input_files": [str(path) for path in paths],
        "rows_before_deduplication": int(before),
        "duplicate_rows_removed": int(duplicate_count),
    }
    return combined, metadata


def save_eda(frame: pd.DataFrame, figures_dir: Path) -> None:
    """Save a readable class-distribution plot."""
    try:
        figures_dir.mkdir(parents=True, exist_ok=True)
        order = frame["Label"].value_counts().index.tolist()
        plt.figure(figsize=(9, 5))
        sns.countplot(data=frame, x="Label", order=order, color="#3478b8")
        plt.title("CIC-IDS2017 class distribution after cleaning")
        plt.xlabel("Mapped class")
        plt.ylabel("Flow count (log scale)")
        plt.yscale("log")
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(figures_dir / "class_distribution.png", dpi=160)
        plt.close()
    except Exception as exc:
        raise RuntimeError(f"Could not create class distribution figure: {exc}") from exc


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/raw"), help="Folder containing extracted CIC CSVs")
    parser.add_argument("--download-url", help="Optional direct URL to a ZIP archive or a single CSV")
    parser.add_argument("--output", type=Path, default=Path("data/processed.parquet"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    try:
        source_dir = args.source_dir
        if args.download_url:
            downloaded = Path("data/downloads/cicids2017_download")
            archive = downloaded.with_suffix(".zip")
            download_archive(args.download_url, archive)
            source_dir.mkdir(parents=True, exist_ok=True)
            if zipfile.is_zipfile(archive):
                with zipfile.ZipFile(archive) as zipped:
                    zipped.extractall(source_dir)
            else:
                csv_target = source_dir / "downloaded.csv"
                shutil.copyfile(archive, csv_target)
        files = discover_csvs(source_dir)
        frame, metadata = clean_and_merge(files)
        if frame.empty:
            raise ValueError("Cleaning produced no rows")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(args.output, index=False)
        save_eda(frame, args.reports_dir / "figures")
        counts = {str(label): int(count) for label, count in frame["Label"].value_counts().sort_index().items()}
        summary = {
            **metadata,
            "dataset": "CIC-IDS2017",
            "output": str(args.output),
            "shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
            "class_counts": counts,
            "feature_columns": [column for column in frame.columns if column != "Label"],
            "cleaning": "trim column names; map labels; coerce features to numeric; remove all-missing rows; replace missing/non-finite feature values with per-column medians; remove duplicates",
        }
        summary_path = args.reports_dir / "phase1_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Wrote %s with shape %s; class counts: %s", args.output, frame.shape, counts)
        LOGGER.info("Summary: %s", summary_path)
        return 0
    except Exception as exc:
        LOGGER.error("Phase 1 pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
