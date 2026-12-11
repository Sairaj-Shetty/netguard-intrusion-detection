# NetGuard (quick start)

CIC-IDS2017 intrusion detection with XGBoost, LightGBM and a 1-D CNN, served through Streamlit with
Supabase persistence. **The full project documentation lives in the repository root:
[`../README.md`](../README.md)** — problem statement, architecture, measured results, limitations and
deployment steps are maintained there so the two copies cannot drift.

## 60-second orientation

| I want to… | Go to                                              |
|---|---|
| Understand the project, results and limitations | [`../README.md`](../README.md) |
| See the metrics and error analysis | [`reports/evaluation_report.md`](reports/evaluation_report.md) |
| Know the exact verified environment and lockfile evidence | [`reports/environment.md`](reports/environment.md) |
| Read the technical decisions and trade-offs | [`DECISIONS.md`](DECISIONS.md) |
| Know phase status, evidence and next steps | [`PROJECT_HANDOFF.md`](PROJECT_HANDOFF.md) |
| Run a phase | [`PHASE2.md`](PHASE2.md), [`PHASE3.md`](PHASE3.md), [`PHASE4.md`](PHASE4.md), [`PHASE5.md`](PHASE5.md) |

## Commands (run from this directory, Python 3.12)

```bash
python3.12 -m venv .venv312
. .venv312/bin/activate                  # Windows: .\.venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip check
```

Optional exact environment (hash-pinned, universal lock):

```bash
uv pip sync --python .venv312/bin/python requirements.lock
```

Pipeline (requires the CIC-IDS2017 CSVs under `data/raw/`; retrains models):

```bash
python scripts/01_download.py
python scripts/02_preprocess.py
python scripts/03_train_xgb.py     # requires a CUDA-enabled XGBoost build
python scripts/04_train_cnn.py
```

Application (needs `.env` — copy `.env.example`):

```bash
streamlit run app/streamlit_app.py
```

Tests (offline, no credentials or model download):

```bash
python -m pytest -q      # 34 tests
```

## Model artifact

The served model is the existing XGBoost bundle (`xgboost_v1.joblib`, 78 flow features, 5 classes) hosted
on Hugging Face Hub. The CNN remains an offline comparison model and is not loaded by the app. Model
weights and datasets are gitignored; do not commit them.
