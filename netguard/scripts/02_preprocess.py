#!/usr/bin/env python3
"""Validate and canonicalize the Phase 1 Parquet dataset for model training."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.features import split_features_target

LOGGER = logging.getLogger("netguard.preprocess")


def preprocess(source: Path, destination: Path) -> tuple[int, int]:
    """Validate schema and labels, then write a clean Parquet copy."""
    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input dataset does not exist: {source}")
        frame = pd.read_parquet(source)
        features, labels, _ = split_features_target(frame)
        result = features
        result["Label"] = labels
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(destination, index=False)
        return int(result.shape[0]), int(result.shape[1])
    except Exception as exc:
        raise RuntimeError(f"Preprocessing failed for {source}: {exc}") from exc


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/model_ready.parquet"))
    args = parser.parse_args()
    try:
        rows, columns = preprocess(args.input, args.output)
        LOGGER.info("Wrote %s (%d rows, %d columns)", args.output, rows, columns)
        return 0
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
