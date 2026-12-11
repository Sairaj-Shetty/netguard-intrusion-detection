# Phase 5 — quality, documentation and reproducibility

Phase 5 is a documentation and reproducibility phase. It **does not** retrain models, alter datasets,
regenerate reports, change the Supabase schema, or modify any trained artifact. All changes are
documentation plus one additional lockfile.

## Delivered

| Deliverable | File |
|---|---|
| Professional project overview (problem, objectives, Mermaid architecture, data, results, limitations, setup, execution, deployment) | `../README.md` (repository root, the GitHub landing page) |
| Concise quick start that defers to the root README | `README.md` |
| Final technical decisions, trade-offs and rejected alternatives | `DECISIONS.md` |
| Evaluation report derived from tracked metrics and confusion matrices | `reports/evaluation_report.md` |
| Verified environment record and lockfile evidence | `reports/environment.md` |
| Fully resolved, hash-pinned Python 3.12 lock (106 packages, 1,701 hashes) | `requirements.lock` |
| Phase notes (this file) | `PHASE5.md` |
| Phase status, evidence and next steps | `PROJECT_HANDOFF.md` |

`requirements.txt` was **not** modified: `xgboost==3.4.1` already declares `Requires-Python >=3.12`, and
no dependency pin was found to be wrong.

## Feature-count reconciliation (78, not 77)

An earlier Phase 5 planning note mentioned "77 features" for `reports/metrics.json`. That was a manual
miscount in the plan, not a project inconsistency. Re-verified by inspection:

```text
metrics.json[xgboost].features = 78
metrics.json[lightgbm].features = 78
phase1_summary.feature_columns = 78
phase1_summary.shape = {'rows': 2522362, 'columns': 79}  -> 78 features + Label
identical lists (xgboost vs phase1): True   (same names, same order)
```

The pipeline derives features as "every column except `Label`" (`src/features.py`), the training script
records that list in `metrics.json` and stores it inside the joblib bundle (`scripts/03_train_xgb.py`), and
the app displays the bundle's feature count at startup. **78 features** is the single consistent schema;
there is no 77-feature variant anywhere in the code, reports or artifacts.

## Dependency and environment validation

Executed on 2026-12-10 in a Linux x86_64 sandbox with **CPython 3.12.9** (built from source because the
sandbox image ships only 3.11) and **no GPU**. Full evidence: `reports/environment.md`.

| Check | Result |
|---|---|
| All 14 pins exist with Python-3.12-compatible artifacts | yes (PyPI metadata for each pinned version) |
| `uv pip sync --python <py312> requirements.lock` | installed 106 packages |
| `python -m pytest -q` (uv lock env) | **34 passed** |
| `uv pip check` | all installed packages compatible |
| `pip install --require-hashes --only-binary=:all: -r requirements.lock` | succeeded, hashes verified |
| `python -m pip check` (pip env) | no broken requirements |
| `python -m pytest -q` (pip lock env) | **34 passed** |
| Windows hash coverage (per-package, against PyPI metadata) | 89 Windows-applicable packages, **all** covered (22 native win_amd64 + 67 pure-Python); 17 Linux-only CUDA/triton entries correctly marker-guarded |
| `python -m py_compile src/... app/...` | exit 0 |

**What this proves and what it does not.** It proves the pins and the lock are installable, internally
consistent and adequate for the test suite on Linux/CPython 3.12 through both uv and pip. It does **not**
prove Windows installation, and it does **not** prove CUDA behaviour: the sandbox has no GPU
(`torch.cuda.is_available() is False`, no `nvidia-smi`), so no GPU claim is made.

## Reproducing this phase

```bash
cd netguard
python -m pytest -q

# exact-environment check (any Python 3.12 interpreter)
uv venv --python 3.12 /tmp/ng-lock
uv pip sync --python /tmp/ng-lock/bin/python requirements.lock
/tmp/ng-lock/bin/python -m pytest -q
uv pip check --python /tmp/ng-lock/bin/python

# regenerate the lock (only if requirements change; review the diff)
uv pip compile requirements.txt --universal --python-version 3.12 \
    --generate-hashes --no-annotate --no-header -o requirements.lock
```

To re-derive every table in `reports/evaluation_report.md` from the tracked JSON, use the snippet in that
report (§8). No retraining is involved.

## Deliberately not done

- No model retraining, fine-tuning or re-scoring; `reports/metrics.json` and
  `reports/phase3_comparison.json` are the original run outputs.
- No dataset or artifact changes; `data/`, `models/` and the Hugging Face bundle are untouched.
- No Supabase schema changes; `supabase/schema.sql` is unchanged.
- No new runtime dependencies; `uv` was used only as a sandbox tool to generate and verify the lock and is
  not added to the project.
- No CNN confusion-matrix figure and no GitHub Actions workflow (deferred by decision, with reasons in
  `DECISIONS.md` D16).
- No claim of a live deployment, Windows verification or CUDA verification.
