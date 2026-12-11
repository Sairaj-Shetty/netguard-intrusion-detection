# Phase 3 — CNN and model comparison

Run only after Phase 1 has created the real Parquet dataset and Phase 2 has trained both tree models:

```bash
cd netguard
python scripts/04_train_cnn.py
```

The script repeats the seed-42 stratified holdout so the tree models and CNN are scored on the same test partition. It selects up to 32 features using the already-fitted XGBoost feature importance, fits a scaler on the CNN training partition only, and reserves a stratified validation partition from training for early stopping. The CNN uses class-weighted cross-entropy. Latency is a measured, warmed, single-pass inference time on exactly 10,000 holdout rows, reported in milliseconds per row. It fails explicitly if fewer than 10,000 holdout rows are available rather than fabricating a number.

Generated outputs: `models/cnn_v1.pt`, `models/cnn_scaler_v1.joblib`, `reports/phase3_comparison.json`, and `reports/phase3_comparison.csv`. The comparison includes per-class holdout metrics for XGBoost, LightGBM, and CNN. Which model wins and why cannot be stated before training on the real data; review the recorded errors and scores rather than assuming the CNN is better.
