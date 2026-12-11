# Phase 2 — features and tree-model training

From `netguard/`, install `requirements.txt`, then run the real-data pipeline:

```bash
python scripts/02_preprocess.py
python scripts/03_train_xgb.py
```

The training script requires the Phase 1 `data/processed.parquet` (or the validated `data/model_ready.parquet` output from preprocessing). It performs an 80/20 stratified holdout using seed 42, omits feature scaling from the tree pipelines (tree splits are invariant to monotonic scaling, so a `StandardScaler` would only add fold-local memory copies), computes balanced sample weights from the training split, and uses five sampled parameter configurations with three-fold `RandomizedSearchCV` by default. Cross-validation uses macro-F1; the holdout is untouched by model selection.

For the RTX 5080 / 32 GB RAM desktop, the safe defaults are serial CV dispatch (`--search-jobs 1`), four XGBoost estimator threads, and four LightGBM estimator threads. XGBoost is explicitly configured for CUDA and the script checks both the installed XGBoost build and the fitted booster configuration; it fails rather than claiming GPU training if those checks do not confirm CUDA. LightGBM remains CPU-based. The tree-model pipelines omit `StandardScaler` because scaling is not needed for tree split construction and would allocate extra fold-local arrays. CV folds and search iterations remain at their configured defaults.

The metrics JSON reports measured classwise precision, recall, F1, support, confusion matrix, macro one-vs-rest average precision, benign false-positive rate, CV best score, and selected parameters. Outputs are `models/xgboost_v1.joblib`, `models/lightgbm_v1.joblib`, `reports/metrics.json`, and per-model confusion plots. Model weights are ignored by Git. Do not quote any metric until the run completes on the actual CIC-IDS2017 dataset.
