#!/usr/bin/env python3
"""Stratified XGBoost and LightGBM training, light randomized tuning, evaluation."""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, build_info

from src.evaluate import evaluate_predictions, save_confusion_matrix
from src.features import CLASSES, split_features_target

LOGGER = logging.getLogger("netguard.train")
SEED = 42


def require_cuda_build() -> None:
    """Fail early if the installed XGBoost package lacks compiled CUDA support."""
    try:
        info = build_info()
        if not bool(info.get("USE_CUDA", False)):
            raise RuntimeError(
                "This XGBoost installation reports USE_CUDA=False. Install/activate a CUDA-enabled "
                "XGBoost build before running the GPU training search."
            )
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"Could not verify XGBoost CUDA build: {exc}") from exc


def require_cuda_estimator(estimator: XGBClassifier) -> None:
    """Confirm the fitted XGBoost booster recorded CUDA as its active device."""
    try:
        configuration = json.loads(estimator.get_booster().save_config())

        def contains_cuda_device(value: Any) -> bool:
            if isinstance(value, dict):
                return any((key == "device" and str(item).startswith("cuda")) or contains_cuda_device(item)
                           for key, item in value.items())
            if isinstance(value, list):
                return any(contains_cuda_device(item) for item in value)
            return False

        if not contains_cuda_device(configuration):
            raise RuntimeError(
                "XGBoost completed but its fitted booster configuration does not confirm a CUDA device; "
                "refusing to report this run as GPU training. Check the XGBoost/CUDA installation and logs."
            )
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"Could not verify the fitted XGBoost device: {exc}") from exc


def model_searches(seed: int, xgb_threads: int = 4, lightgbm_threads: int = 4) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Build tree-only pipelines with separate bounded estimator thread counts.

    StandardScaler is intentionally omitted: monotonic feature scaling is not
    needed for tree split construction and would allocate transformed copies
    inside each cross-validation fit.
    """
    if xgb_threads < 1 or lightgbm_threads < 1:
        raise ValueError("Estimator thread counts must both be >= 1")
    xgb = Pipeline([("model", XGBClassifier(
        objective="multi:softprob", num_class=len(CLASSES), eval_metric="mlogloss",
        tree_method="hist", device="cuda", random_state=seed,
        n_jobs=xgb_threads, verbosity=0,
    ))])
    lgbm = Pipeline([("model", LGBMClassifier(
        objective="multiclass", num_class=len(CLASSES), random_state=seed,
        n_jobs=lightgbm_threads, verbosity=-1,
    ))])
    return {
        "xgboost": (xgb, {
            "model__n_estimators": [150, 250, 400], "model__max_depth": [4, 6, 8],
            "model__learning_rate": [0.03, 0.08, 0.12], "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        }),
        "lightgbm": (lgbm, {
            "model__n_estimators": [150, 250, 400], "model__max_depth": [-1, 8, 16],
            "model__num_leaves": [15, 31, 63], "model__learning_rate": [0.03, 0.08, 0.12],
            "model__subsample": [0.8, 1.0], "model__colsample_bytree": [0.8, 1.0],
        }),
    }


def train(data_path: Path, model_dir: Path, reports_dir: Path, cv: int = 3,
          iterations: int = 5, search_jobs: int = 1, xgb_threads: int = 4,
          lightgbm_threads: int = 4) -> dict[str, Any]:
    """Train and evaluate both tree models using a fixed stratified holdout."""
    try:
        if not data_path.is_file():
            raise FileNotFoundError(f"Training Parquet not found: {data_path}. Run phase 1 first.")
        if cv < 2 or iterations < 1:
            raise ValueError("cv must be >=2 and iterations >=1")
        if search_jobs < 1 or xgb_threads < 1 or lightgbm_threads < 1:
            raise ValueError("search_jobs, xgb_threads, and lightgbm_threads must all be >= 1")
        require_cuda_build()
        frame = pd.read_parquet(data_path)
        features, target, feature_names = split_features_target(frame)
        counts = target.value_counts()
        missing = [label for label in CLASSES if counts.get(label, 0) < cv + 1]
        if missing:
            raise ValueError(f"Each class needs at least cv+1 ({cv+1}) rows for stratified CV and test; insufficient: {missing}")
        x_train, x_test, y_train_text, y_test_text = train_test_split(
            features, target, test_size=0.20, random_state=SEED, stratify=target,
        )
        # XGBoost requires integer class IDs; this fixed mapping preserves the report order.
        class_to_id = {label: index for index, label in enumerate(CLASSES)}
        y_train = y_train_text.map(class_to_id).astype(int)
        y_test = y_test_text.map(class_to_id).astype(int)
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
        search_results: dict[str, Any] = {}
        model_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        for name, (pipeline, parameters) in model_searches(SEED, xgb_threads, lightgbm_threads).items():
            LOGGER.info("Tuning %s (%d iterations, %d-fold CV)", name, iterations, cv)
            search = RandomizedSearchCV(
                estimator=pipeline, param_distributions=parameters, n_iter=iterations,
                scoring="f1_macro", cv=cv, random_state=SEED, n_jobs=search_jobs,
                pre_dispatch=search_jobs, refit=True, verbose=1, error_score="raise",
            )
            search.fit(x_train, y_train, model__sample_weight=weights)
            fitted = search.best_estimator_
            if name == "xgboost":
                require_cuda_estimator(fitted.named_steps["model"])
            predicted_ids = fitted.predict(x_test).astype(int)
            predicted = np.asarray([CLASSES[index] for index in predicted_ids])
            probabilities = fitted.predict_proba(x_test)
            measured = evaluate_predictions(y_test_text.to_numpy(), predicted, probabilities)
            measured.update({
                "best_cv_macro_f1": float(search.best_score_),
                "best_parameters": search.best_params_,
                "holdout_rows": int(len(y_test)), "training_rows": int(len(y_train)),
                "features": feature_names,
                "split": "80/20 stratified holdout; random_state=42; holdout excluded from model selection",
            })
            joblib.dump({"pipeline": fitted, "feature_names": feature_names, "classes": list(CLASSES),
                         "model_version": "netguard-phase2-v1", "best_parameters": search.best_params_},
                        model_dir / f"{name}_v1.joblib", compress=3)
            save_confusion_matrix(measured, reports_dir / "figures" / f"{name}_confusion_matrix.png", name)
            search_results[name] = measured
        output = {
            "dataset": str(data_path), "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "execution": {"xgboost_device": "cuda", "search_jobs": search_jobs,
                          "xgboost_threads": xgb_threads, "lightgbm_threads": lightgbm_threads,
                          "lightgbm_device": "cpu"},
            "class_counts": {label: int(counts.get(label, 0)) for label in CLASSES},
            "models": search_results,
        }
        (reports_dir / "metrics.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return output
    except Exception as exc:
        if isinstance(exc, (ValueError, FileNotFoundError)):
            raise
        raise RuntimeError(f"Model training/evaluation failed: {exc}") from exc


def main() -> int:
    """Parse training options and run the phase-two workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/model_ready.parquet"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--search-jobs", type=int, default=1, help="Concurrent CV fits (keep at 1 for memory/GPU safety)")
    parser.add_argument("--xgb-threads", type=int, default=4, help="CPU threads per XGBoost estimator fit")
    parser.add_argument("--lightgbm-threads", type=int, default=4, help="CPU threads per LightGBM estimator fit")
    args = parser.parse_args()
    try:
        results = train(args.data, args.models_dir, args.reports_dir, args.cv, args.iterations,
                        args.search_jobs, args.xgb_threads, args.lightgbm_threads)
        for name, metrics in results["models"].items():
            LOGGER.info("%s: CV macro-F1=%.5f; holdout macro PR-AUC=%.5f; BENIGN FPR=%.5f",
                        name, metrics["best_cv_macro_f1"], metrics["macro_average_precision_pr_auc"],
                        metrics["benign_false_positive_rate"])
        return 0
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
