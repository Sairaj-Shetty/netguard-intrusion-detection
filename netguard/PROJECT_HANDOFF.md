# NetGuard project handoff

**Status date:** 2026-12-10
**Current phase:** Phase 5 complete — documentation, evaluation report, dependency lock and validation,
including the post-merge Windows/CUDA environment verification recorded in `reports/environment.md` §4.5
**Next phase:** Phase 6 (deployment) — not started

This document is the single place where phase status, evidence and remaining work are tracked. It
distinguishes four kinds of claims:

- **measured** — read from a tracked artifact in this repository;
- **sandbox-verified** — a command executed in the Linux/CPython 3.12.9 sandbox, recorded in
  `reports/environment.md`;
- **owner-verified** — a command executed by the project owner on the Windows/CPython 3.12.10 machine
  (lock install, `pip check`, tests, and the separate cu128 CUDA override), recorded in
  `reports/environment.md` §4.5;
- **reported** — stated by the project owner without an equivalent recorded run (for example the Phase 4
  Supabase/Hugging Face integration and the Phase 2–3 GPU training runs).

---

## 1. Executive state

- The full pipeline (CIC-IDS2017 ingestion → cleaning → tree training → CNN comparison → Streamlit app →
  Supabase persistence → analytics) is implemented and has been run end-to-end on real data by the project
  owner.
- **XGBoost is the served model.** Measured on the frozen holdout: macro-F1 0.9333668, macro PR-AUC
  0.9680366, BENIGN FPR 0.001190 — ahead of LightGBM (0.9287417 / 0.9663239 / 0.001336) and far ahead of
  the 1-D CNN (0.7028281 / 0.8607992 / 0.060167).
- The CNN's documented weakness is a collapse of `Other` precision to 0.0401: 12,928 `Other` predictions
  for 532 actual rows, 98% of them BENIGN flows.
- Phase 5 delivered a professional root README, a finalized `DECISIONS.md`, an evidence-based
  `reports/evaluation_report.md`, a verified `reports/environment.md`, a hash-pinned universal
  `requirements.lock`, and `PHASE5.md`. **No model was retrained, no dataset or artifact was modified, no
  schema or integration was changed, and no runtime dependency was added.**
- The 34-test suite passes in two independently installed Python 3.12 environments (uv and pip) built from
  the lock; dependency consistency checks are clean in both.
- **Windows and CUDA are now verified** on the owner's machine against `reports/environment.md` §4.5:
  `uv pip sync requirements.lock` on CPython 3.12.10 (89 Windows-applicable packages, the 17 Linux-only
  CUDA/triton entries excluded, `pip check` clean, 34 tests passing), followed by a **separate** cu128
  PyTorch override — the lock itself installs the standard PyPI build and does not provide CUDA — giving
  `torch 2.9.1+cu128`, `torch.cuda.is_available() == True`, `torch.version.cuda == 12.8`, an RTX 5080 and a
  3000 × 3000 GPU matrix multiplication on `cuda:0`.
- **Still not verified anywhere:** a live public deployment, GPU training throughput or latency for this
  environment, and the training-time CUDA toolkit/driver versions. The sandbox remains GPU-less, so no CUDA
  claim originates there.

## 2. Phase status

| Phase | Scope | Status | Evidence |
|---|---|---|---|
| 1 — Data pipeline | download/merge CIC-IDS2017, label mapping, dedupe, median imputation, Parquet + EDA | **Complete** | `reports/phase1_summary.json` (measured: 2,830,743 → 308,381 duplicates removed → 2,522,362 × 79), `reports/figures/class_distribution.png`; run by the owner |
| 2 — Tree models | frozen 80/20 split, RandomizedSearchCV, XGBoost (CUDA) + LightGBM (CPU), metrics + plots | **Complete** | `reports/metrics.json`, `reports/figures/{xgboost,lightgbm}_confusion_matrix.png` (measured) |
| 3 — CNN + comparison | 32-feature 1-D CNN, weighted loss, early stopping, three-model comparison on the same holdout | **Complete** | `reports/phase3_comparison.json` / `.csv` (measured, incl. CNN training history) |
| 4 — Database + app | Supabase schema/RLS, HF model loading, Predict/Feedback/Live Analytics pages, offline tests | **Complete and smoke-tested** | Code in `src/`, `app/`, `supabase/schema.sql`; owner-verified: 100 CSV predictions in Supabase, linked feedback, analytics read-back, HF model load, `pip check`, 34 tests |
| **5 — Quality + docs + reproducibility** | README, DECISIONS, evaluation report, environment record, lockfile, validation | **Complete** | This document, `reports/evaluation_report.md`, `reports/environment.md`, `requirements.lock`, `PHASE5.md`; sandbox validation below |
| 6 — Deployment | HF artifact publishing, Streamlit Cloud, secrets, live prediction + DB row, resume checklist | **Not started** | — |

## 3. Verified results

### 3.1 Measured model performance (source: `reports/metrics.json`, `reports/phase3_comparison.json`)

Holdout: 504,473 rows, 20% stratified, `random_state=42`, shared by all three models, never used for
selection or early stopping.

| Model | Macro-F1 | Macro PR-AUC | BENIGN FPR | Latency ms/row (10k rows) |
|---|---:|---:|---:|---:|
| **XGBoost (served)** | **0.9333668** | **0.9680366** | **0.001190** | **0.001805** |
| LightGBM | 0.9287417 | 0.9663239 | 0.001336 | 0.012755 |
| 1-D CNN | 0.7028281 | 0.8607992 | 0.060167 | 0.026852 |

Selected configurations (measured): XGBoost `n_estimators=400, max_depth=6, learning_rate=0.08,
subsample=1.0, colsample_bytree=1.0`, CV macro-F1 0.9351772, `device=cuda`; LightGBM `n_estimators=250,
num_leaves=31, max_depth=-1, learning_rate=0.03, subsample=1.0, colsample_bytree=0.8`, CV macro-F1
0.9324703, CPU; CNN best epoch 16, best validation loss 0.117549, 21 epochs completed.

Per-class XGBoost: BENIGN 0.9994 F1 (support 419,297), DoS 0.9990 (64,355), BruteForce 0.9624 (2,125),
PortScan 0.9944 (18,164), Other 0.7116 (532). Full analysis: `reports/evaluation_report.md`.

### 3.2 Sandbox verification performed for Phase 5

Environment: Linux x86_64, 2 vCPU, ~3 GB RAM, **no GPU** (`torch.cuda.is_available() is False`,
no `nvidia-smi`), CPython **3.12.9** built from source in the sandbox (the image ships 3.11 only).
Details and caveats: `reports/environment.md`.

| Check | Result |
|---|---|
| `python -m pytest -q` — uv lock environment | **34 passed** |
| `python -m pytest -q` — pip lock environment | **34 passed** |
| `python -m py_compile src/*.py src/models/*.py app/*.py app/pages/*.py` | exit 0 |
| `uv pip check` (lock env) | all installed packages compatible |
| `pip check` (lock env) | no broken requirements |
| `uv pip sync requirements.lock` | 106 packages installed cleanly |
| `pip install --require-hashes --only-binary=:all: -r requirements.lock` | succeeded, hashes verified |
| Windows applicability of the lock (metadata cross-check) | 89 Windows-applicable packages, all hash-covered (22 native + 67 pure-Python); 17 Linux-only CUDA/triton entries marker-guarded |
| Documentation number audit | every decimal figure in the new docs traced to a tracked artifact or to a stated derivation; all relative links resolve |

### 3.3 Results from the owner's machine

**Phase 4 acceptance (reported, not independently reproduced):** 34 automated tests passed; 100 CSV
predictions written to Supabase and verified in the Table Editor; feedback submission succeeded and is
linked by UUID; Live Analytics retrieved the 100 predictions; Hugging Face model loading verified;
`pip check` passed. Windows, Python 3.12.10, PyTorch 2.9.1+cu128, NVIDIA RTX 5080.

**Post-merge environment verification (verified, recorded):** the Windows/Python 3.12.10 part of that
environment was re-verified against commit `fcbc52d` — lock install, `pip check`, 34 tests, and a separate
cu128 override with a real GPU operation. Details and scope caveats: `reports/environment.md` §4.5.

## 4. Sandbox vs. user machine

| Item | This repository / sandbox | Owner's machine |
|---|---|---|
| Python | 3.12.9 (source-built, Linux) | 3.12.10 (Windows) |
| PyTorch | 2.9.1 (`version.cuda == 12.8`, `+cu128` build string) | 2.9.1+cu128 |
| CUDA usable | **no** (no GPU present) | yes — verified: cu128 wheel gives `torch.cuda.is_available() == True`, RTX 5080 detected, 3000 × 3000 GPU matmul on `cuda:0` (`reports/environment.md` §4.5) |
| Lock install | 106 packages (uv env) and 106 (pip env) | 89 Windows-applicable packages; 17 Linux-only packages excluded (`reports/environment.md` §4.5) |
| Test suite | 34 passed (uv env and pip env) | 34 passed before and after the cu128 override (`reports/environment.md` §4.5); 34 passed in Phase 4 (reported) |
| Supabase / HF integration | not executable (no credentials, intentionally) | verified (reported, Phase 4) |
| Live Streamlit deployment | none | not yet (Phase 6) |

Two things are deliberately kept apart: the **lock install** (standard PyPI PyTorch, verified on Windows)
and the **cu128 override** (separate step that provides CUDA). No CUDA, GPU-performance or
Windows-installation claim is made *from the sandbox*; Windows/CUDA evidence comes only from the owner's run
in `reports/environment.md` §4.5.

## 5. Repository and collaboration state

- All project files live under `netguard/`; the root holds `.gitignore` and the project README.
- Baseline: `main` at `dc258d771e966907f4ff5f2d7de516f335d0e83a` ("Fix Phase 4 Supabase and analytics
  integration"). `main` is a single squashed commit, so the four Phase 4 fixes are part of that commit
  rather than separate commits.
- Phase 4 fixes preserved and re-confirmed in Phase 5:
  1. Supabase inserts use `.insert(...).execute()` with no `.select()` chaining (`src/db.py`).
  2. Streamlit secrets are converted with `dict(st.secrets)` (`src/config.py`).
  3. Live Analytics renders a daily bar chart (`dt.floor("D")` + `st.bar_chart`, `app/pages/03_Live_Analytics.py`).
  4. The prediction test fixture derives labels from `flow_a` (`tests/test_predict.py`).
- Phase 5 work is on the session feature branch `arena/4192b362-project-1`; the pull request targets
  `main`. Nothing is pushed directly to `main`.
- An older branch `arena/80696ed1-project-1` exists from a previous session and is stale; it is not used.

## 6. Feature schema: 78 features (reconciled)

An earlier Phase 5 planning note mentioned 77 features. That was a manual miscount in the plan, not a
project inconsistency. Verified in this phase:

```text
metrics.json[xgboost].features = 78          metrics.json[lightgbm].features = 78
phase1_summary.feature_columns = 78          phase1_summary.shape = 2,522,362 x 79  (78 + Label)
xgboost list == phase1 list (names and order)
```

`src/features.py` derives features as "every column except `Label`"; `scripts/03_train_xgb.py` records that
list in `metrics.json` and stores it in the joblib bundle; the app reports the bundle's feature count at
startup. The CNN uses 32 of the same features, selected by XGBoost importance and listed in
`reports/phase3_comparison.json`. There is no 77- or 79-feature model input anywhere.

## 7. Evidence inventory

| Artifact | What it proves |
|---|---|
| `reports/phase1_summary.json` | dataset provenance: 8 source files, row/duplicate counts, 78-feature schema, class counts |
| `reports/metrics.json` | tree-model per-class metrics, confusion matrices, PR-AUC, BENIGN FPR, CV scores, chosen parameters, execution device (`cuda` / CPU) |
| `reports/phase3_comparison.json` | three-model comparison on the same holdout, CNN training history, 32 selected features, measured 10k-row latency, `device: cuda` |
| `reports/phase3_comparison.csv` | compact comparison table |
| `reports/figures/*.png` | class distribution; XGBoost and LightGBM confusion-matrix heatmaps (no CNN figure was produced) |
| `reports/evaluation_report.md` | Phase 5 analysis: measured vs derived vs hypothesis, error budget, Wilson intervals, limits of inference |
| `reports/environment.md` | Phase 5 environment and lockfile verification, CUDA/Windows caveats |
| `requirements.txt` / `requirements.lock` | maintained pins / fully resolved hash-pinned environment |
| `supabase/schema.sql` | tables, constraints, indexes, RLS enabled with no public policies |
| `tests/` | 34 offline tests (fakes for Supabase, deterministic fake estimator) |

Not present in the repository, by design: `data/`, `models/`, `.env`, and any credential. The Hugging Face
bundle is the only copy of the served weights.

## 8. Environment facts and gaps

Known from recorded artifacts: XGBoost trained with `device=cuda`, LightGBM on CPU, `search_jobs=1`,
4 threads per estimator, CNN trained on `cuda`.

**Verified on the owner's machine** (`reports/environment.md` §4.5): Windows 64-bit, Python 3.12.10, uv
0.13.14, PyTorch `2.9.1+cu128` (via the separate cu128 override), `torch.version.cuda == 12.8`, NVIDIA
GeForce RTX 5080, `torch.cuda.is_available() == True`, and a 3000 × 3000 GPU matrix multiplication on
`cuda:0`.

**Reported but not re-verified in that run:** 32 GB RAM and XGBoost `USE_CUDA=True` (from the Phase 2–4
narrative, not asserted by the Phase 5 verification).

**Not recorded anywhere:** Python/pip freeze at training time, CUDA toolkit and driver versions, OS build
number, a `pip freeze` dump, or a reproducible CPU/GPU benchmark. Because the training environment was never
captured as a freeze, the Phase 5 lock is a *new* resolution (PyPI, 2026-12-10) that reproduces the direct
pins and the passing test suite; it is not claimed to be byte-identical to the environment that produced
`reports/metrics.json`.

## 9. Limitations to carry forward

1. Single benchmark capture environment (CIC-IDS2017); no production-traffic validation.
2. `Other` merges unrelated attack families and has 532 holdout rows → wide uncertainty (Wilson 95% for
   XGBoost `Other` precision: 0.5703–0.6397).
3. Aggregate-only evaluation: no per-row predictions/probabilities were persisted, so no feature-level
   attribution is possible from the artifacts.
4. `BruteForce` recall is 0.9581 (XGBoost) and its errors are almost entirely BruteForce→Other.
5. No class-weight ablation for the CNN, so the 787.19 weight ratio is not isolated as the cause of its
   `Other` behaviour.
6. Latency is not device-matched (XGBoost/CNN on GPU, LightGBM on CPU).
7. Windows installation of the lock and CUDA availability are **verified at environment level**
   (`reports/environment.md` §4.5), but GPU training throughput/latency for this environment, and the
   training-time CUDA toolkit/driver versions, remain unverified.
8. No CI workflow; the documented test command is the regression gate.

## 10. Phase 6 — next steps (reproducible)

1. ~~**Confirm the environment on the owner's machine** (closes limitation 7).~~ **Closed** — executed by
   the project owner on Windows/CPython 3.12.10 against `fcbc52d`, with results in
   `reports/environment.md` §4.5: lock sync (89 Windows-applicable packages, Linux-only entries excluded,
   `pip check` clean, 34 passed) and then a **separate** cu128 override (`torch 2.9.1+cu128`, CUDA
   available, `version.cuda 12.8`, RTX 5080, 3000 × 3000 GPU matmul, `pip check` clean, 34 passed).
   Optional follow-up: capture `python -m pip freeze` and `nvidia-smi` output if a durable record of
   driver/OS details is wanted.
2. **Publish the model artifact** to a Hugging Face model repository as `xgboost_v1.joblib`; tag the
   revision and set `HF_REVISION` accordingly.
3. **Deploy to Streamlit Community Cloud** from `main` with main file path `netguard/app/streamlit_app.py`;
   add `SUPABASE_URL`, `SUPABASE_KEY`, `HF_REPO_ID` (and `HF_TOKEN` if private) as app secrets.
4. **Live acceptance test:** load the app, run one manual prediction and one CSV batch, confirm rows in
   Supabase, submit feedback for one prediction, confirm Live Analytics shows them, and confirm the
   write-failure warning appears when Supabase is misconfigured.
5. **Record the deployment** (URL, date, model revision, screenshots if desired) in this document and the
   README status block — only after it is actually live.
6. Optional, only if the project owner wants them: a CNN confusion-matrix figure, a CI workflow, or a
   finer-grained label ontology (`Other` split into its constituent families) — the last would be a new
   training phase, not a documentation change.

## 11. Ground rules for future phases

- Do not retrain models or regenerate `reports/metrics.json` / `reports/phase3_comparison.json` to "tidy"
  them; they are the record of the original runs.
- Do not modify datasets or trained artifacts, and do not add `data/`, `models/`, or secrets to Git.
- Do not change the Supabase schema or the working integrations without a schema migration and a new smoke
  test.
- Do not claim a metric, hardware detail or deployment that is not traceable to an artifact or an
  explicit owner report.
- Keep `requirements.txt` as the maintained pin list; regenerate `requirements.lock` only when pins change,
  and review the diff.
- Any future work that changes the held-out protocol invalidates comparability with the numbers in
  `README.md`; say so explicitly if that happens.
