#!/usr/bin/env python3
"""Train an early-stopped 1D-CNN and compare it honestly with phase-two models."""
from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import torch

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import canonicalize_labels, evaluate_predictions
from src.features import CLASSES, split_features_target
from src.models.cnn import FlowCNN

LOGGER = logging.getLogger("netguard.cnn")
SEED = 42


def log_label_values(name: str, values: Any) -> None:
    """Log labels' concrete container type, dtype, and distinct observed values."""
    try:
        array = np.asarray(values)
        unique = np.unique(array)
        LOGGER.info("%s: container=%s dtype=%s unique_values=%s",
                    name, type(values).__name__, array.dtype, unique.tolist())
    except Exception as exc:
        raise RuntimeError(f"Could not inspect labels for {name}: {exc}") from exc


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNGs for repeatable training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_cnn(x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray, y_valid: np.ndarray,
            class_count: int, epochs: int, patience: int, batch_size: int,
            device: torch.device) -> tuple[FlowCNN, dict[str, Any]]:
    """Fit CNN with weighted cross-entropy and validation-loss early stopping."""
    if epochs < 1 or patience < 1 or batch_size < 2:
        raise ValueError("epochs and patience must be >=1; batch_size must be >=2")
    try:
        set_seed(SEED)
        model = FlowCNN(x_train.shape[1], class_count).to(device)
        unique = np.unique(y_train)
        weights = compute_class_weight(class_weight="balanced", classes=unique, y=y_train)
        class_weights = torch.ones(class_count, dtype=torch.float32, device=device)
        class_weights[torch.as_tensor(unique, dtype=torch.long, device=device)] = torch.as_tensor(weights, dtype=torch.float32, device=device)
        loss_function = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)))
        valid_x = torch.from_numpy(x_valid).to(device)
        valid_y = torch.from_numpy(y_valid.astype(np.int64)).to(device)
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                            pin_memory=device.type == "cuda")
        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch, stale = 0, 0
        history: list[dict[str, float]] = []
        for epoch in range(1, epochs + 1):
            model.train()
            train_loss_sum, train_rows = 0.0, 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(batch_y)
                train_rows += len(batch_y)
            model.eval()
            with torch.inference_mode():
                valid_loss = float(loss_function(model(valid_x), valid_y).item())
            mean_train_loss = train_loss_sum / max(train_rows, 1)
            history.append({"epoch": epoch, "train_loss": mean_train_loss, "validation_loss": valid_loss})
            LOGGER.info("epoch %d/%d train_loss=%.5f validation_loss=%.5f", epoch, epochs, mean_train_loss, valid_loss)
            if valid_loss < best_loss:
                best_loss, best_epoch, stale = valid_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= patience:
                    LOGGER.info("Early stopping at epoch %d; best epoch was %d", epoch, best_epoch)
                    break
        if best_state is None:
            raise RuntimeError("Training did not produce a valid checkpoint")
        model.load_state_dict(best_state)
        model.eval()
        return model, {"best_epoch": best_epoch, "best_validation_loss": best_loss,
                       "epochs_completed": len(history), "history": history}
    except Exception as exc:
        if isinstance(exc, (ValueError, RuntimeError)):
            raise
        raise RuntimeError(f"CNN training failed: {exc}") from exc


def cnn_probabilities(model: FlowCNN, features: np.ndarray, device: torch.device,
                      batch_size: int = 4096) -> np.ndarray:
    """Return softmax probabilities in bounded batches, preserving input order."""
    if features.ndim != 2 or features.shape[1] != model.feature_count or len(features) == 0:
        raise ValueError("CNN inference input must be non-empty and match the trained feature count")
    try:
        model.eval()
        parts: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(features), batch_size):
                tensor = torch.from_numpy(np.asarray(features[start:start + batch_size], dtype=np.float32)).to(device)
                parts.append(torch.softmax(model(tensor), dim=1).cpu().numpy())
        return np.concatenate(parts, axis=0)
    except Exception as exc:
        raise RuntimeError(f"CNN prediction failed: {exc}") from exc


def validate_cnn_artifacts(model_path: Path, scaler_path: Path,
                           expected_features: list[str]) -> None:
    """Reload saved CNN/scaler and validate their schema before reporting success."""
    try:
        for path in (model_path, scaler_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"CNN artifact is missing or empty: {path}")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        if checkpoint.get("classes") != list(CLASSES):
            raise ValueError("Saved CNN class order does not match canonical CLASSES")
        if checkpoint.get("feature_names") != expected_features:
            raise ValueError("Saved CNN feature order does not match selected feature names")
        if not isinstance(checkpoint.get("state_dict"), dict) or not checkpoint["state_dict"]:
            raise ValueError("Saved CNN checkpoint has no state_dict")
        scaler = joblib.load(scaler_path)
        feature_count = len(expected_features)
        if getattr(scaler, "n_features_in_", None) != feature_count:
            raise ValueError("Saved CNN scaler feature count does not match CNN checkpoint")
        if np.asarray(getattr(scaler, "mean_", [])).shape != (feature_count,):
            raise ValueError("Saved CNN scaler mean has an invalid shape")
        if np.asarray(getattr(scaler, "scale_", [])).shape != (feature_count,):
            raise ValueError("Saved CNN scaler scale has an invalid shape")
        if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():
            raise ValueError("Saved CNN scaler contains non-finite parameters")
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, ValueError)):
            raise
        raise RuntimeError(f"Could not validate saved CNN artifacts: {exc}") from exc


def benchmark(callable_predict: Any, values: Any, rows: int = 10_000) -> float:
    """Measure one warmed inference pass over exactly rows and return ms/row."""
    if len(values) < rows:
        raise ValueError(f"Need at least {rows} holdout rows to report requested latency; found {len(values)}")
    sample = values[:rows]
    try:
        callable_predict(sample[:min(64, rows)])  # warm-up (excluded)
        started = time.perf_counter()
        callable_predict(sample)
        return (time.perf_counter() - started) * 1000.0 / rows
    except Exception as exc:
        raise RuntimeError(f"10k-row latency benchmark failed: {exc}") from exc


def train(data_path: Path, models_dir: Path, reports_dir: Path, epochs: int = 30,
          patience: int = 5, batch_size: int = 1024, top_k: int = 32) -> dict[str, Any]:
    """Train CNN on XGBoost-selected features and compare all models on the same holdout."""
    try:
        if not data_path.is_file():
            raise FileNotFoundError(f"Training dataset not found: {data_path}; run phase 1 and 2 first")
        xgb_path, lgbm_path = models_dir / "xgboost_v1.joblib", models_dir / "lightgbm_v1.joblib"
        if not xgb_path.is_file() or not lgbm_path.is_file():
            raise FileNotFoundError("Both phase-two model bundles are required in the models directory")
        frame = pd.read_parquet(data_path)
        features, target, names = split_features_target(frame)
        counts = target.value_counts()
        if any(counts.get(label, 0) < 3 for label in CLASSES):
            raise ValueError("At least three real rows per class are required for train/validation/test splits")
        x_train_full, x_test, y_train_full_text, y_test_text = train_test_split(
            features, target, test_size=0.20, random_state=SEED, stratify=target)
        xgb_bundle = joblib.load(xgb_path)
        xgb_pipeline = xgb_bundle.get("pipeline")
        if xgb_pipeline is None or list(xgb_bundle.get("feature_names", [])) != names:
            raise ValueError("XGBoost bundle feature schema does not match training data")
        estimator = xgb_pipeline.named_steps.get("model")
        if estimator is None or not hasattr(estimator, "feature_importances_"):
            raise ValueError("XGBoost bundle lacks feature importances for CNN feature selection")
        importance = np.asarray(estimator.feature_importances_)
        selected_count = min(max(4, top_k), len(names))
        selected_indices = np.argsort(importance)[::-1][:selected_count]
        selected_names = [names[index] for index in selected_indices]
        x_train_text, x_valid_text, y_train_text, y_valid_text = train_test_split(
            x_train_full[selected_names], y_train_full_text, test_size=0.15,
            random_state=SEED, stratify=y_train_full_text)
        class_to_id = {label: index for index, label in enumerate(CLASSES)}
        y_train = y_train_text.map(class_to_id).to_numpy(dtype=np.int64)
        y_valid = y_valid_text.map(class_to_id).to_numpy(dtype=np.int64)
        y_test_raw = y_test_text.to_numpy()
        log_label_values("test labels", y_test_raw)
        y_test = canonicalize_labels(y_test_raw)
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train_text).astype(np.float32)
        x_valid = scaler.transform(x_valid_text).astype(np.float32)
        x_test_scaled = scaler.transform(x_test[selected_names]).astype(np.float32)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, training_info = fit_cnn(x_train, y_train, x_valid, y_valid, len(CLASSES), epochs,
                                       patience, batch_size, device)
        cnn_prob = cnn_probabilities(model, x_test_scaled, device)
        cnn_pred_ids = np.argmax(cnn_prob, axis=1)
        log_label_values("CNN predictions before mapping", cnn_pred_ids)
        cnn_pred = canonicalize_labels(cnn_pred_ids)
        cnn_metrics = evaluate_predictions(y_test, cnn_pred, cnn_prob)
        models_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "feature_count": selected_count,
                    "class_count": len(CLASSES), "feature_names": selected_names,
                    "classes": list(CLASSES), "scaler_mean": scaler.mean_.tolist(),
                    "scaler_scale": scaler.scale_.tolist(), "model_version": "netguard-cnn-v1"},
                   models_dir / "cnn_v1.pt")
        joblib.dump(scaler, models_dir / "cnn_scaler_v1.joblib", compress=3)
        validate_cnn_artifacts(models_dir / "cnn_v1.pt", models_dir / "cnn_scaler_v1.joblib", selected_names)
        comparison: dict[str, Any] = {}
        for model_name, bundle_path in (("xgboost", xgb_path), ("lightgbm", lgbm_path)):
            bundle = joblib.load(bundle_path)
            pipeline = bundle["pipeline"]
            if bundle.get("classes") != list(CLASSES):
                raise ValueError(f"{model_name} bundle class order does not match canonical CLASSES")
            estimator = pipeline.named_steps.get("model")
            expected_ids = np.arange(len(CLASSES))
            if estimator is None or not np.array_equal(np.asarray(estimator.classes_), expected_ids):
                raise ValueError(f"{model_name} estimator class IDs do not match CLASSES order 0..{len(CLASSES)-1}")
            raw_prediction = pipeline.predict(x_test)
            log_label_values(f"{model_name} predictions before mapping", raw_prediction)
            prediction = canonicalize_labels(raw_prediction)
            probabilities = pipeline.predict_proba(x_test)
            metrics = evaluate_predictions(y_test, prediction, probabilities)
            latency = benchmark(pipeline.predict, x_test)
            comparison[model_name] = {
                "macro_f1": float(metrics["per_class"]["macro avg"]["f1-score"]) if "macro avg" in metrics["per_class"] else float(np.mean([metrics["per_class"][label]["f1-score"] for label in CLASSES])),
                "macro_pr_auc": metrics["macro_average_precision_pr_auc"],
                "inference_latency_ms_per_row_on_10000": latency,
                "holdout_metrics": metrics,
            }
        cnn_latency = benchmark(lambda batch: cnn_probabilities(model, scaler.transform(batch[selected_names]).astype(np.float32), device), x_test)
        comparison["cnn"] = {
            "macro_f1": float(np.mean([cnn_metrics["per_class"][label]["f1-score"] for label in CLASSES])),
            "macro_pr_auc": cnn_metrics["macro_average_precision_pr_auc"],
            "inference_latency_ms_per_row_on_10000": cnn_latency,
            "holdout_metrics": cnn_metrics,
        }
        output = {
            "dataset": str(data_path), "seed": SEED,
            "holdout": "Same 20% stratified holdout (random_state=42) for all three models; never used for selection or early stopping",
            "cnn_features": selected_names, "cnn_training": training_info,
            "device": str(device), "comparison": comparison,
        }
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "phase3_comparison.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        table = pd.DataFrame([{"model": name, "macro_f1": row["macro_f1"], "macro_pr_auc": row["macro_pr_auc"],
                              "inference_latency_ms_per_row_on_10000": row["inference_latency_ms_per_row_on_10000"]}
                             for name, row in comparison.items()])
        table.to_csv(reports_dir / "phase3_comparison.csv", index=False)
        return output
    except Exception as exc:
        if isinstance(exc, (ValueError, FileNotFoundError)):
            raise
        raise RuntimeError(f"Phase 3 training/comparison failed: {exc}") from exc


def main() -> int:
    """Parse options and execute phase-three training/comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/model_ready.parquet"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=32)
    args = parser.parse_args()
    try:
        result = train(args.data, args.models_dir, args.reports_dir, args.epochs, args.patience,
                       args.batch_size, args.top_k)
        for name, values in result["comparison"].items():
            LOGGER.info("%s macro-F1=%.5f macro-PR-AUC=%.5f latency=%.6f ms/row on 10k",
                        name, values["macro_f1"], values["macro_pr_auc"],
                        values["inference_latency_ms_per_row_on_10000"])
        return 0
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())