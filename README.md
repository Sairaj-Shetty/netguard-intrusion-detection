# NetGuard — Network Intrusion Detection with Explainable-Grade Evaluation Discipline

🚀 **[Live Demo — Launch NetGuard Dashboard](https://netguard-intrusion-detection-sdl7dznjynwjzdgaxysajk.streamlit.app/)**

NetGuard classifies network flows from the CIC-IDS2017 benchmark into five traffic classes (`BENIGN`, `DoS`, `BruteForce`, `PortScan`, `Other`), compares three model families on a single frozen holdout, serves the strongest model through a Streamlit application, and persists predictions and user feedback in Supabase for live analytics.

The project's guiding rule is that **every number in the documentation is traceable to a tracked artifact or is explicitly labelled as a hypothesis**. Where evidence is missing, the documentation says so rather than filling the gap.

- **Project status:** Phases 1–5 complete — data processing, model training and comparison, evaluation, application development, documentation and reproducibility.
- **Deployment:** Public Streamlit Community Cloud deployment is available. The dashboard has been successfully opened. Full end-to-end verification of prediction, batch prediction, Supabase persistence, feedback and live analytics on the new deployment is still pending.
- **Live application:** [https://netguard-intrusion-detection-sdl7dznjynwjzdgaxysajk.streamlit.app/](https://netguard-intrusion-detection-sdl7dznjynwjzdgaxysajk.streamlit.app/)
- **Machine learning model:** XGBoost trained on the CIC-IDS2017 dataset, using 78 network-flow features to classify five traffic categories.
- **Model hosting:** Hugging Face Hub.
- **Application:** Streamlit dashboard with Predict, Feedback and Live Analytics pages.
- **Database:** Supabase for prediction records, feedback and analytics.
- **Reproducibility:** Python 3.12, pinned top-level requirements and a fully resolved hash-pinned `requirements.lock`. See [`netguard/reports/environment.md`](netguard/reports/environment.md).
- **Environment verification:** The lock and 34-test suite are verified on Linux/CPython 3.12 and Windows/CPython 3.12.10. CUDA was separately verified on the project owner's RTX 5080 machine using a cu128 PyTorch override. The universal lock itself installs the standard PyPI PyTorch build and does not provide CUDA. Evidence: [`netguard/reports/environment.md`](netguard/reports/environment.md) §4.5.

---

## 1. Problem statement

Network intrusion detection systems must separate hostile traffic from legitimate traffic while keeping
false alarms low enough that operators act on them. Two things are hard in practice:

1. **Class imbalance.** In CIC-IDS2017, 83.1% of cleaned flows are `BENIGN`; the rarest class (`Other`)
   is 0.1055% of the data. A model that ignores rare attacks can still look accurate.
2. **Evaluation honesty.** Attack classes overlap in flow-level statistics, holdout splits leak if they
   are reused for tuning, and a single accuracy number hides which attacks are missed and which benign
   traffic is wrongly flagged.

NetGuard addresses both: stratified evaluation with a frozen holdout, macro-averaged metrics that cannot
be dominated by `BENIGN`, per-class precision/recall, explicit confusion matrices, and a written analysis
that separates measured facts from proposed explanations.

## 2. Objectives

- Build a reproducible pipeline from raw CIC-IDS2017 CSVs to a cleaned, validated Parquet dataset.
- Train and tune gradient-boosted tree models (XGBoost, LightGBM) and a 1-D CNN on identical splits.
- Compare them on macro-F1, macro one-vs-rest PR-AUC, per-class errors, BENIGN false-positive rate and
  measured 10k-row inference latency.
- Serve the best model with a documented, low-friction interface (manual flow entry and CSV batch).
- Persist predictions and user feedback, and expose live analytics over stored predictions.
- Document decisions, limitations and evidence so the work can be reviewed, reproduced and extended.

## 3. Headline results (measured)

Frozen 20% stratified holdout, `random_state=42`, 504,473 rows, identical for all three models. The
holdout was never used for hyperparameter search or CNN early stopping.

| Model | Macro-F1 | Macro PR-AUC | BENIGN FPR | Latency ms/row (10k rows) |
|---|---:|---:|---:|---:|
| **XGBoost** (served) | **0.9333668** | **0.9680366** | **0.001190** | **0.001805** |
| LightGBM | 0.9287417 | 0.9663239 | 0.001336 | 0.012755 |
| 1-D CNN | 0.7028281 | 0.8607992 | 0.060167 | 0.026852 |

Per-class XGBoost results on the same holdout:

| Class | Precision | Recall | F1 | Holdout support |
|---|---:|---:|---:|---:|
| BENIGN | 1.0000 | 0.9988 | 0.9994 | 419,297 |
| DoS | 0.9982 | 0.9997 | 0.9990 | 64,355 |
| BruteForce | 0.9668 | 0.9581 | 0.9624 | 2,125 |
| PortScan | 0.9896 | 0.9993 | 0.9944 | 18,164 |
| Other | 0.6055 | 0.8628 | 0.7116 | 532 |

Source: `netguard/reports/metrics.json` and `netguard/reports/phase3_comparison.json`, produced by the
Phase 2/3 runs on the project owner's machine. Latency was measured on that machine (XGBoost and the CNN
on CUDA, LightGBM on CPU), so the latency column mixes device and algorithm effects — see
[`netguard/reports/evaluation_report.md`](netguard/reports/evaluation_report.md) §2.

**What the results mean in one paragraph.** Both tree models solve `BENIGN`, `DoS` and `PortScan` almost
completely; the macro average is dragged down by `BruteForce` (4.2%–6.3% error, almost entirely into
`Other`) and by `Other` itself, which is a residual bucket of unrelated attack families with only 532
holdout rows. XGBoost leads on every summary statistic and produces fewer BENIGN false positives than LightGBM
(499 vs 560, FPR 0.001190 vs 0.001336), so it is the served model. The CNN is not competitive on
this tabular representation: it predicts `Other` 12,928 times for 532 actual rows and misclassifies 6.0% of
BENIGN traffic.

## 4. System architecture

```mermaid
flowchart LR
  subgraph DATA["Data pipeline (Phase 1-2)"]
    A["CIC-IDS2017 flow CSVs<br/>8 files"] --> B["01_download.py<br/>merge · label mapping · dedupe · median impute"]
    B --> C[("data/processed.parquet")]
    C --> D["02_preprocess.py<br/>schema + label validation"]
    D --> E[("data/model_ready.parquet<br/>2,522,362 x 79")]
  end

  subgraph TRAIN["Offline training and evaluation (Phase 2-3)"]
    E --> F["03_train_xgb.py<br/>80/20 stratified split · RandomizedSearchCV<br/>XGBoost on CUDA · LightGBM on CPU"]
    E --> G["04_train_cnn.py<br/>32 XGBoost-selected features<br/>1-D CNN · weighted loss · early stopping"]
    F --> H[("models/xgboost_v1.joblib")]
    F --> I[("models/lightgbm_v1.joblib")]
    G --> J[("models/cnn_v1.pt<br/>models/cnn_scaler_v1.joblib")]
    F --> K["reports/metrics.json<br/>confusion matrices"]
    G --> L["reports/phase3_comparison.json / .csv"]
  end

  subgraph SERVE["Serving and persistence (Phase 4)"]
    H --> M["Hugging Face Hub<br/>versioned model repository"]
    M --> N["Streamlit app<br/>st.cache_resource · CPU inference"]
    N --> O["Predict page<br/>manual form or CSV batch"]
    N --> P["Feedback page"]
    O --> Q[("Supabase predictions")]
    P --> R[("Supabase feedback")]
    Q --> S["Live Analytics page<br/>daily counts · label mix · model version"]
    R --> S
  end
```

Only the XGBoost bundle is deployed for inference. The CNN and LightGBM bundles exist for the offline
comparison and are not loaded by the application.

## 5. Dataset and preprocessing

**Source.** CIC-IDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick), eight
per-day flow CSVs. The dataset is **not** redistributed in this repository; `netguard/data/` is gitignored
and must be populated locally under the source's terms.

**Label ontology.** Raw CIC-IDS2017 labels are mapped to five classes:

| Class | Source labels (examples) |
|---|---|
| `BENIGN` | `BENIGN` |
| `DoS` | DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest, DDoS, Heartbleed |
| `BruteForce` | FTP-Patator, SSH-Patator, brute-force variants |
| `PortScan` | PortScan |
| `Other` | Infiltration, Web Attack (Brute Force / XSS / SQL Injection), and any remaining non-empty attack label |

**Cleaning pipeline** (`netguard/scripts/01_download.py`, `02_preprocess.py`):

1. Discover all CSVs recursively under `data/raw/`, read with UTF-8 BOM tolerance.
2. Trim whitespace from column names (CIC files contain leading spaces), locate and rename the label column.
3. Normalize labels into the five classes; an empty label is a hard error, never silently dropped.
4. Coerce every other column to numeric, drop rows whose features are entirely missing, and replace
   missing/non-finite values with the column's finite median (zero when a column has no finite median).
5. Remove exact duplicate rows, write `data/processed.parquet`.
6. Validate the schema and label set, then write `data/model_ready.parquet`.

**Measured dataset facts** (`netguard/reports/phase1_summary.json`):

| Property | Value |
|---|---|
| Rows before deduplication | 2,830,743 |
| Duplicate rows removed | 308,381 |
| Final shape | 2,522,362 rows × 79 columns |
| Model input | **78 flow features** + `Label` |

| Class | Rows | Share | Holdout rows |
|---|---:|---:|---:|
| BENIGN | 2,096,484 | 83.1159% | 419,297 |
| DoS | 321,775 | 12.7569% | 64,355 |
| BruteForce | 10,622 | 0.4211% | 2,125 |
| PortScan | 90,819 | 3.6006% | 18,164 |
| Other | 2,662 | 0.1055% | 532 |

The 78-feature schema is consistent everywhere it appears: the Phase 1 summary lists 78 feature columns,
`reports/metrics.json` records the same 78 names in the same order for both tree models, and the training
code derives them as "all columns except `Label`" (`src/features.py`). The deployed XGBoost bundle stores
that same 78-name list and the app displays its length at startup. The 32 CNN inputs are a subset chosen
by XGBoost feature importance and recorded in `reports/phase3_comparison.json`.

## 6. Models and selection

| Model | Configuration (recorded) | Role |
|---|---|---|
| XGBoost | `multi:softprob`, `hist` tree method, `device=cuda`, best search point `n_estimators=400`, `max_depth=6`, `learning_rate=0.08`, `subsample=1.0`, `colsample_bytree=1.0`; 5 sampled configurations × 3-fold CV, macro-F1 selection | **Served model** |
| LightGBM | `multiclass`, CPU, best search point `n_estimators=250`, `num_leaves=31`, `max_depth=-1`, `learning_rate=0.03`, `subsample=1.0`, `colsample_bytree=0.8` | Benchmark / comparison |
| 1-D CNN | `Conv1d→BatchNorm→ReLU→MaxPool ×2 → FC(128) → Dropout(0.25) → FC(5)`, 32 scaled features, weighted cross-entropy, AdamW, early stopping (best epoch 16, stopped at 21) | Offline comparison only |

Class imbalance is handled with inverse-frequency balanced weights for the tree models (sample weights
computed from the training partition of each CV fit) and a class-weighted cross-entropy for the CNN.

Selection rationale and trade-offs, including why scaling is omitted for tree models and why the CNN
receives only 32 features, are documented in [`netguard/DECISIONS.md`](netguard/DECISIONS.md).

## 7. Error analysis summary

The full analysis — confusion matrices per model, per-class error budgets, derived precision/recall
checks, Wilson intervals for small-support classes, and an explicit separation of measured findings from
hypotheses — is in [`netguard/reports/evaluation_report.md`](netguard/reports/evaluation_report.md).

Recorded highlights:

- `BruteForce` errors are almost entirely `BruteForce → Other` (88 of 89 for XGBoost, 134 of 134 for
  LightGBM, 238 of 248 for the CNN). The direction is measured; the explanation is a hypothesis.
- `Other` is where the models diverge: XGBoost emits 758 `Other` predictions for 532 actual rows,
  LightGBM 876, the CNN 12,928 (98% of the CNN's `Other` predictions are BENIGN flows).
- The CNN's BENIGN false-positive rate (0.060167) is ~50× the tree models' and is dominated by
  BENIGN→`Other` (12,156), BENIGN→PortScan (6,412) and BENIGN→DoS (5,074).

## 8. Repository layout

```text
netguard/
├── app/                      Streamlit entry point and pages (Predict, Feedback, Live Analytics)
├── scripts/                  01 download/clean, 02 preprocess, 03 train trees, 04 train CNN
├── src/                      config, Supabase access, model loading, inference, features, evaluation
│   └── models/cnn.py         FlowCNN definition
├── supabase/schema.sql       predictions + feedback tables, indexes, RLS
├── tests/                    34 offline tests (no network, credentials or model download)
├── reports/                  measured artifacts + evaluation_report.md + environment.md
├── requirements.txt          human-maintained top-level pins (Python 3.12)
├── requirements.lock         fully resolved, hash-pinned universal lock
├── DECISIONS.md              technical decisions, trade-offs, limitations
├── PROJECT_HANDOFF.md        phase status, evidence, next steps
├── PHASE2.md … PHASE5.md     per-phase execution notes
└── README.md                 quick start (defers to this file)
```

## 9. Local setup

### 9.1 Prerequisites

- **Python 3.12** (required: `xgboost==3.4.1` declares `Requires-Python >=3.12`).
- Git, and enough disk for the CIC-IDS2017 CSVs (~500 MB compressed, several GB extracted).
- Optional: an NVIDIA GPU with CUDA for the Phase 2 GPU search, and a PyTorch CUDA wheel. CPU-only setups
  can run the application and the test suite; see §9.4.

### 9.2 Install dependencies (from `netguard/`)

```bash
cd netguard
python3.12 -m venv .venv312
. .venv312/bin/activate                  # Windows PowerShell: .\.venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip check
```

For an exactly reproducible environment (optional, recommended for CI or a fresh machine):

```bash
python -m pip install uv
uv pip sync --python .venv312/bin/python requirements.lock
# Windows: uv pip sync --python .venv312\Scripts\python.exe requirements.lock
```

Both paths are verified on Linux/CPython 3.12 (34 tests pass, `pip check` clean), and `uv pip sync
requirements.lock` is additionally verified on Windows/CPython 3.12.10: 89 Windows-applicable packages
installed, the 17 Linux-only CUDA/triton entries correctly excluded, `pip check` clean, 34 tests passing.
That Windows install uses the standard PyPI PyTorch build; CUDA requires the separate override in §9.4.
See [`netguard/reports/environment.md`](netguard/reports/environment.md) §4.5 for the evidence and caveats.

### 9.3 Configure secrets

```bash
cp .env.example .env      # then fill in real values; .env is gitignored
```

| Variable | Purpose |
|---|---|
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_KEY` | **server-side** service-role key (never shipped to the browser) |
| `HF_REPO_ID` | Hugging Face model repository, e.g. `account/netguard-models` |
| `HF_TOKEN` | read token, only for a private model repository |
| `HF_REVISION` | revision/branch/tag of the model artifact (default `main`) |
| `HF_MODEL_FILENAME` | artifact name in the repo (default `xgboost_v1.joblib`) |
| `SUPABASE_PAGE_SIZE` | analytics pagination size (default 1000) |
| `ANALYTICS_MAX_ROWS` | analytics row cap, must be ≥ page size (default 50000) |

Resolution order is OS environment → Streamlit secrets → `.env`. Secrets are never written to logs or UI.

### 9.4 GPU PyTorch — separate override, training only

The universal lock installs the standard PyPI PyTorch build. A CUDA-capable PyTorch is a **separate,
deliberate override** applied *after* the lock is synced: the pinned version (`2.9.1`) does not change, only
the distribution source does.

```powershell
python -m pip install --force-reinstall torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Verified on Windows/CPython 3.12.10 with that override in place: `torch 2.9.1+cu128`,
`torch.cuda.is_available() == True`, `torch.version.cuda == 12.8`, an RTX 5080 detected, a 3000 × 3000 GPU
matrix multiplication completed on `cuda:0`, `pip check` still clean and 34 tests still passing
([`netguard/reports/environment.md`](netguard/reports/environment.md) §4.5).

Hosted inference does not require this: `src/model_loader.py` forces the XGBoost estimator to CPU.

## 10. Running the pipeline

All commands run from `netguard/`. Each script fails loudly instead of fabricating output.

```bash
# 1. acquire + clean CIC-IDS2017 (place the CSVs under data/raw/ first, or pass --download-url)
python scripts/01_download.py
# -> data/processed.parquet, reports/phase1_summary.json, reports/figures/class_distribution.png

# 2. validate and canonicalize the modelling dataset
python scripts/02_preprocess.py
# -> data/model_ready.parquet

# 3. train + tune XGBoost (CUDA) and LightGBM (CPU)
python scripts/03_train_xgb.py
# -> models/xgboost_v1.joblib, models/lightgbm_v1.joblib, reports/metrics.json, confusion-matrix figures

# 4. train the CNN on the 32 selected features and compare all three models
python scripts/04_train_cnn.py
# -> models/cnn_v1.pt, models/cnn_scaler_v1.joblib, reports/phase3_comparison.json / .csv
```

Notes:

- `03_train_xgb.py` verifies at runtime that the installed XGBoost build reports `USE_CUDA=True` and that
  the fitted booster recorded a CUDA device; it refuses to report a run as GPU training otherwise.
  CPU-only machines cannot run this script as written.
- The holdout is used once, after tuning. Do not re-run scripts with a different split and compare the
  resulting numbers to the ones in this README.
- These steps retrain models. Phase 5 explicitly did not run them.

## 11. Running the application

```bash
cd netguard
streamlit run app/streamlit_app.py
```

Pages:

- **Predict** — enter all 78 flow features manually, or upload a CSV containing every model feature
  (an optional `Label` column is ignored). Results show label, confidence and per-class probabilities,
  with a CSV download. Persistence status is explicit: a full success banner, a *partial write* error with
  the confirmed count, or a warning that results were computed but not confirmed in the database.
- **Feedback** — pick one of the 25 most recent stored predictions and record correct/incorrect plus an
  optional comment, linked by UUID foreign key.
- **Live Analytics** — date-bounded (UTC) daily prediction counts, predicted-label distribution and model
  version breakdown, with a visible warning when the configured row cap truncates the range.

Model loading is cached process-wide via `st.cache_resource`; the Hugging Face artifact is validated
(classes, feature schema, estimator class IDs) before use, and inference is pinned to CPU.

## 12. Database setup

1. Create a Supabase project.
2. Run [`netguard/supabase/schema.sql`](netguard/supabase/schema.sql) in the SQL editor. It creates
   `public.predictions` and `public.feedback` (FK with `on delete cascade`), supporting indexes, and
   enables RLS on both tables **without** public policies.
3. Put the service-role key in server-side configuration only (`.env` locally, Streamlit secrets in the
   cloud). Predictions are inserted in bounded chunks; feedback attaches to previously returned UUIDs.

## 13. Deployment

### 13.1 Publish the model artifact

Upload the existing bundle (do **not** retrain or edit it) to a Hugging Face **model** repository as
`xgboost_v1.joblib`, or set `HF_MODEL_FILENAME` to the name you use. For a private repository, create a
read-only token and set `HF_TOKEN` server-side.

### 13.2 Streamlit Community Cloud

1. Push this repository to GitHub (default branch `main`).
2. In Streamlit Community Cloud, create an app from the repo with
   **main file path** `netguard/app/streamlit_app.py`.
3. Add the secrets as flat keys in the app settings: `SUPABASE_URL`, `SUPABASE_KEY`, `HF_REPO_ID`, and
   `HF_TOKEN` if the model repository is private. Do not put them in the repository.
4. Deploy, then confirm the landing page reports the model version and 78 features, run one prediction,
   and verify the row in Supabase Table Editor.

**Status:** the deployment steps above are documented and the integration path was smoke-tested locally
in Phase 4 (prediction rows, feedback rows and analytics all verified against Supabase). A live public
deployment URL is not recorded in this repository; completing and verifying it is Phase 6 work.

## 14. Verification and testing

```bash
cd netguard
python -m pytest -q
python -m py_compile src/*.py src/models/*.py app/*.py app/pages/*.py
```

The suite is offline: it uses fakes for Supabase and a deterministic fake estimator, so no credentials,
network access or model download are needed.

| Check | Where verified | Result |
|---|---|---|
| 34 tests | Linux sandbox, CPython 3.12.9, `requirements.lock` via uv | 34 passed |
| 34 tests | Linux sandbox, CPython 3.12.9, `requirements.lock` via pip | 34 passed |
| `uv pip sync requirements.lock` + `pip check` + 34 tests | Project owner's Windows machine, CPython 3.12.10 | 89 Windows-applicable packages installed, 17 Linux-only entries excluded, `pip check` clean, 34 passed (verified — [`environment.md`](netguard/reports/environment.md) §4.5) |
| CUDA PyTorch override (separate from the lock) | Project owner's Windows machine, CPython 3.12.10 | `torch 2.9.1+cu128`, `cuda.is_available() == True`, `version.cuda == 12.8`, RTX 5080 detected, 3000 × 3000 GPU matmul on `cuda:0`, `pip check` clean, 34 passed (verified — [`environment.md`](netguard/reports/environment.md) §4.5) |
| Supabase/HF integration | Project owner's machine (Phase 4) | 100 CSV predictions verified in Supabase, feedback linked, analytics retrieved them, HF model load verified (reported) |
| GPU training | Project owner's machine (Phases 2–3) | XGBoost `device=cuda`, CUDA build asserted in-script (reported) |

Sandbox vs. user-machine distinctions are tracked in
[`netguard/reports/environment.md`](netguard/reports/environment.md) and
[`netguard/PROJECT_HANDOFF.md`](netguard/PROJECT_HANDOFF.md).

## 15. Limitations

- **Single capture environment.** CIC-IDS2017 is one lab network; the reported metrics do not establish
  performance on production traffic, encrypted traffic, or newer attack families.
- **Coarse label ontology.** `Other` merges several unrelated attack families into 532 holdout rows, so
  its precision is unstable and its semantics are weak.
- **Evaluation is aggregate-only.** Per-row predictions and probability matrices were not persisted, so
  there is no feature-level (e.g. SHAP) explanation of the observed confusions.
- **`BruteForce` remains the weakest real class** (recall 0.9581 for the served model) and it fails almost
  entirely in one direction, into `Other`.
- **No class-weight ablation** for the CNN, so the effect of the 787× weight ratio is not isolated.
- **Latency is not device-matched** (XGBoost/CNN on GPU, LightGBM on CPU).
- **No live deployment is claimed.** Hosted Streamlit behaviour, secret handling in the cloud, and
  cold-start model download times are unverified.
- **Windows and CUDA are verified for the environment, not for training or throughput.** A Windows
  CPython 3.12.10 install of the lock, and a GPU matmul with the separate cu128 override, are recorded in
  [`reports/environment.md`](netguard/reports/environment.md) §4.5. The Phase 2/3 training runs were not
  reproduced in that verification, and no GPU latency or throughput was measured.
- Dataset rows are not hash-pinned in the reports, so exact cross-model row identity rests on the shared
  split configuration rather than an artifact.

## 16. Documentation index

| Document | Contents |
|---|---|
| [`netguard/README.md`](netguard/README.md) | Concise quick start |
| [`netguard/DECISIONS.md`](netguard/DECISIONS.md) | Final technical decisions, trade-offs, rejected alternatives |
| [`netguard/reports/evaluation_report.md`](netguard/reports/evaluation_report.md) | Measured metrics, confusion matrices, error analysis, hypotheses |
| [`netguard/reports/environment.md`](netguard/reports/environment.md) | Versions, lockfile verification, CUDA/GPU caveats, sandbox vs. user machine |
| [`netguard/PROJECT_HANDOFF.md`](netguard/PROJECT_HANDOFF.md) | Phase status, verified evidence, remaining work |
| `netguard/PHASE2.md` – `PHASE5.md` | How each phase was executed |
| `netguard/supabase/schema.sql` | Database schema with RLS |

## 17. Data source and attribution

CIC-IDS2017: Canadian Institute for Cybersecurity, University of New Brunswick —
<https://www.unb.ca/cic/datasets/ids-2017.html>. Obtain the data from the official source (or a permitted
mirror) and comply with its terms; the dataset is not redistributed here. The commonly cited reference is
Sharafaldin, Lashkari and Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion
Traffic Characterization* (ICISSP 2018).
