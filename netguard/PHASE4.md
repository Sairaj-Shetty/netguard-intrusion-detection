# Phase 4 — Supabase and Streamlit application

## Implemented

- `supabase/schema.sql`: prediction and feedback tables, constraints, indexes, and RLS enabled without public policies.
- `src/config.py`: local `.env`, environment-variable, and Streamlit Cloud secret configuration. Environment variables take precedence, then Streamlit secrets, then `.env`.
- `src/db.py`: server-side Supabase client, batched prediction writes with partial-write accounting, recent prediction lookup, feedback writes, and date-bounded analytics reads.
- `src/model_loader.py`: download the existing XGBoost joblib bundle from Hugging Face Hub and validate its feature/class schema. Loaded inference is forced to CPU so it can run on Streamlit Cloud.
- `src/predict.py`: validate and reorder input features, run chunked XGBoost inference, map class IDs through canonical `CLASSES`, and validate probability rows.
- `app/streamlit_app.py` and `app/pages/`: cached model startup plus Predict, Feedback, and Live Analytics pages.
- `tests/test_db.py`, `tests/test_predict.py`, `tests/test_config.py`: focused tests using fakes; no live credentials or network required.

## Local configuration

1. Use Python 3.12. `requirements.txt` now pins XGBoost 3.4.1 to match the existing serialized model, and PyTorch 2.9.1 to match the tested local environment. For local RTX 5080 training, install the CUDA 12.8 PyTorch wheel using the command in `README.md`. The deployed Streamlit inference path uses XGBoost only; it does not load the CNN.
2. Ensure the environment has the requirements installed and run `python -m pip check`. Do not expose secrets in chat.
3. Copy `.env.example` to `.env` in this directory and fill `SUPABASE_URL`, `SUPABASE_KEY`, and `HF_REPO_ID`. For a private HF repo, set a read-only `HF_TOKEN`. Never commit `.env`.
4. Run `supabase/schema.sql` in the Supabase SQL Editor. Keep table RLS enabled and do not add anon/public policies; the Streamlit server must use its server-side service-role secret.
5. Ensure the HF model repository contains the existing Phase 2 bundle as `xgboost_v1.joblib` (or set `HF_MODEL_FILENAME`). Upload it from your machine through the HF UI/CLI; this code does not retrain or alter the artifact.
6. Launch from `netguard/`:

   ```powershell
   .\.venv312\Scripts\Activate.ps1
   streamlit run app/streamlit_app.py
   ```

   In Streamlit Community Cloud, enter the same keys as flat `st.secrets` values. Keep the Supabase service-role and HF read tokens exclusively server-side.

## Local smoke test

1. Confirm the home page reports a loaded model and its feature count.
2. On Predict, submit a manual flow or upload a CSV containing all XGBoost feature columns. Confirm the output label/confidence and a success banner for the Supabase write.
3. In Supabase Table Editor, confirm a `predictions` row has features, label, confidence, model version, and source.
4. On Feedback, select the new prediction, submit Yes/No and an optional comment, then confirm its `feedback` row and `prediction_id` foreign key.
5. On Live Analytics, select a date range containing the prediction and confirm count-over-time, label distribution, and model-version charts.
6. With Supabase not configured/unavailable, verify prediction output displays a visible database warning rather than claiming it was saved. With HF configuration missing, verify the app displays setup guidance and does not expose tokens.

## Test commands

From `netguard/`:

```powershell
python -m pytest -q
python -m py_compile src/config.py src/db.py src/model_loader.py src/predict.py app/*.py app/pages/*.py
```

No live model download, database write, or credential is needed for the unit tests.
