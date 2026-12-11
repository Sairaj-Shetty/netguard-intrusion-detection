# NetGuard technical decisions

Final, consolidated record of the decisions behind this repository, their rationale, their trade-offs and
the alternatives that were rejected. Each decision is written so a reviewer can check it against the code
and the tracked reports. Superseded drafts are intentionally not kept; the "Rejected alternatives"
sections record what was considered.

Evidence conventions used below: **measured** = present in `reports/*.json`; **verified** = a command was
executed and its result recorded in `reports/environment.md`; **reported** = supplied by the project owner
for their own machine and not reproducible in this sandbox.

---

## D1. Dataset and label ontology

**Decision.** Train only on CIC-IDS2017 flow CSVs, mapped to five classes: `BENIGN`, `DoS`, `BruteForce`,
`PortScan`, `Other`.

**Rationale.** The dataset is a standard, citable benchmark with per-flow features and enough labelled
attack traffic to compare model families. Five classes keep the problem small enough to evaluate honestly
while separating the three attack types the project targets (`DoS`, `BruteForce`, `PortScan`).

**Trade-off.** `Other` merges Infiltration and the Web Attack variants into one residual class. It is
0.1055% of the cleaned data (2,662 rows; 532 holdout rows) and is heterogeneous by construction, which
caps how meaningful its precision can be. Measured precision for `Other` is 0.6055 (XGBoost) and 0.5594
(LightGBM) — see `reports/evaluation_report.md` §5.2.

**Consequence accepted.** Class-level conclusions about `Other` are weaker than for the other four
classes, and any future work that needs per-attack-family detection requires a finer ontology, not a
better model on this one.

## D2. Feature schema

**Decision.** Use **all** numeric CIC-IDS2017 columns except the label: **78 features** plus `Label`
(79 columns). Do not hand-select, drop or re-derive features for the tree models. Keep the duplicate
`Fwd Header Length.1` column that the source CSVs contain.

**Rationale.** The dataset's schema is stable per file, and keeping it preserves comparability with the
published CIC-IDS2017 baselines. Dropping a column would silently change the model input contract that
the serialized bundle and the application both depend on.

**Verification of the count (Phase 5).** `reports/phase1_summary.json` lists 78 feature columns and a
79-column shape; `reports/metrics.json` records the identical 78 names, in identical order, for both tree
models; the training code derives features as "every column except `Label`" (`src/features.py`); the
served bundle stores that 78-name list, which the app reports at startup. There is no 77-feature or
79-feature variant anywhere in the pipeline.

**Trade-off.** Two columns are effectively duplicated in meaning (`Fwd Header Length` and
`Fwd Header Length.1`). Trees tolerate this; a linear or distance-based model would not without cleanup.

## D3. Preprocessing policy

**Decision.** Trim column names, map labels, coerce features to numeric, drop rows whose features are all
missing, replace missing/non-finite values with the column's finite median (zero if none exists), then
remove exact duplicate rows.

**Rationale.** Median imputation keeps every flow and is robust to CIC-IDS2017's `Infinity`/`NaN` artefacts
in rate features. Deduplication matters: 308,381 of 2,830,743 rows (10.9%) were exact duplicates
(measured), and leaving them in would leak near-identical rows across the train/holdout boundary.

**Trade-off.** Duplicate removal changes the class distribution and shrinks the dataset; median imputation
distorts tails for heavily-infilled columns. Both are accepted for reproducibility over squeezing out
accuracy, and both are recorded in `reports/phase1_summary.json`.

**Rejected.** Dropping rows with any missing value (would lose attack rows), mean imputation (less robust
to outliers in rate features), and leaving duplicates (leakage).

## D4. Split and evaluation protocol

**Decision.** One stratified 80/20 holdout with `random_state=42`, reserved from all tuning. Hyperparameter
selection uses 3-fold `RandomizedSearchCV` with macro-F1 scoring **inside** the training partition only.
The CNN carves a stratified 15% validation slice out of the training partition for early stopping. All
three models are scored on the same holdout definition.

**Rationale.** A single frozen holdout keeps the three models comparable and prevents the optimism of
repeated re-splitting. Macro-F1 as the selection metric prevents `BENIGN` (83% of rows) from dominating
model choice.

**Trade-off.** One holdout means no confidence intervals for the *split*, and the numbers are point
estimates. Small classes carry real sampling uncertainty: Wilson 95% intervals for `Other` precision are
0.5703–0.6397 (XGBoost) and 0.5263–0.5919 (LightGBM), which overlap — so "XGBoost has better `Other`
precision" is **not** a supportable claim from this holdout alone. See
`reports/evaluation_report.md` §6.

**Accepted limitation.** The reports do not record row IDs or a dataset hash, so identical holdout
membership across the three runs rests on the shared split configuration and seed, not on an artifact.

## D5. Metrics reported

**Decision.** Report per-class precision/recall/F1/support, confusion matrices, macro one-vs-rest PR-AUC,
BENIGN false-positive rate, CV best macro-F1, and measured 10k-row inference latency. Do not report a
bare accuracy figure as a headline.

**Rationale.** Accuracy is ~83% for a model that predicts `BENIGN` unconditionally, so it is uninformative
here. BENIGN FPR is the operational cost of false alarms, and it is the metric where the CNN fails
(0.060167 versus 0.001190 measured).

**Trade-off.** Macro averages are dominated by the two rare classes, so a model can look mediocre while
being operationally excellent on `BENIGN`/`DoS`/`PortScan`. Both views are therefore reported.

## D6. Imbalance handling

**Decision.** Tree models: inverse-frequency balanced **sample weights** passed per CV fit. CNN: balanced
**class weights in the cross-entropy loss**.

**Rationale.** Reweighting avoids resampling (no synthetic flows, no information loss) and keeps the
holdout distribution untouched.

**Trade-off (measured).** The CNN weights are extreme — `Other` 189.42 versus `BENIGN` 0.24063, a ratio of
787.19 (derived from the recorded training counts). The observed effect is a very wide `Other` region:
12,928 `Other` predictions for 532 actual rows, 98% of them BENIGN. Tree weights produce a far milder
distortion (758 and 876 predictions). **No ablation without class weights was run**, so the weight ratio is
consistent with the CNN's behaviour but is not proven to be its sole cause.

## D7. Model selection — XGBoost served

**Decision.** Serve XGBoost; keep LightGBM and the CNN as offline comparisons.

**Rationale (measured).** XGBoost leads on macro-F1 (0.9333668 vs 0.9287417 vs 0.7028281), macro PR-AUC
(0.9680366 vs 0.9663239 vs 0.8607992) and BENIGN false positives (499 vs 560 vs 25,228 out of 419,297).
It also has the lowest measured latency (0.001805 ms/row on 10k rows).

**Trade-off.** The XGBoost–LightGBM gap on macro-F1 is small (0.0046251) and could plausibly flip on a
different split; XGBoost was chosen because it wins on *all three* summary statistics simultaneously and
because the tree search was already configured for CUDA on the project owner's hardware. The latency
advantage is **not** a clean algorithmic claim: XGBoost and the CNN were benchmarked on GPU while LightGBM
was benchmarked on CPU, so device and implementation effects are mixed.

**Rejected.** Serving the CNN (0.23 macro-F1 lower, ~50× BENIGN FPR, and the slowest measured inference),
and shipping an ensemble (no evidence gathered, adds serving complexity, and would have required a new
evaluation protocol).

## D8. Why scaling is omitted for tree models

**Decision.** No `StandardScaler` in the XGBoost/LightGBM pipelines. The CNN **does** use a scaler, fitted
on the CNN training partition only.

**Rationale.** Tree splits are invariant to monotonic feature scaling, so scaling only allocates extra
fold-local copies during cross-validation. The CNN consumes continuous standardized inputs and is
scale-sensitive, so it needs the scaler; fitting it only on the training partition prevents holdout
statistics from leaking into training.

**Trade-off.** The tree bundle cannot be reused with a linear model without adding a scaler step, and a
reviewer expecting a "standard" sklearn pipeline will not find one.

## D9. CNN design and its role

**Decision.** 1-D CNN (`Conv1d → BatchNorm → ReLU → MaxPool` twice, `FC(128) → Dropout(0.25) → FC(5)`) on
the 32 highest-importance XGBoost features, float32 standardized inputs, AdamW, early stopping on
validation loss (patience 5).

**Rationale.** A small network on a compact feature subset keeps training tractable on a single GPU and
tests whether learned local feature interactions beat tree ensembles on this representation. Feature
selection by tree importance is a cheap, reproducible dimensionality reduction.

**Trade-off (measured).** It does not beat the trees on this tabular task, and it is the slowest of the
three (0.026852 ms/row). Training showed validation-loss spikes (epochs 7, 12, 14: 3.3293, 1.0757, 3.7988)
and selected epoch 16. The 32-feature input may omit information the trees use, but that was not ablated.

**Rejected.** Feeding the raw 78 features (untested), a deeper/residual network (untested, and Phase 3 was
scoped to one honest comparison), and per-flow sequence/packet-level modelling (no packet captures are
retained in the pipeline).

## D10. Latency measurement protocol

**Decision.** Measure one warmed single pass over exactly 10,000 holdout rows, divide by 10,000, report
ms/row. Fail rather than extrapolate when fewer than 10,000 rows are available.

**Rationale.** It is a like-for-like protocol across the three models, and it refuses to fabricate numbers
when the holdout is too small.

**Trade-off.** Batch-1 streaming latency (the realistic per-flow case) is not measured, and device
differences are not controlled (see D7). The figures are comparative, not capacity-planning numbers.

## D11. Serving architecture

**Decision.** Serve the existing XGBoost joblib bundle through Streamlit (multipage), downloading it from
Hugging Face Hub at startup, cached process-wide with `st.cache_resource`, and forcing CPU inference
(`device="cpu"`, `n_jobs=2`) after schema validation.

**Rationale.** Streamlit Community Cloud is CPU-only, so GPU optimism would fail in deployment. Caching
avoids re-downloading a model on every interaction. Validating class order, feature schema and estimator
class IDs before inference protects against serving a mismatched artifact.

**Trade-off.** CPU inference is slower than the GPU benchmark in `reports/metrics.json`; cold start
depends on Hugging Face availability; and a CPU-pinned estimator means GPU acceleration in production is
deliberately unused.

**Rejected.** Bundling weights in the repository (git history bloat, contradicts the artifact policy),
downloading on every page load (latency, rate limits), and loading the CNN for inference (no evidence it
improves outcomes here).

## D12. Persistence, schema and access control

**Decision.** Supabase tables `predictions` and `feedback` (FK with `on delete cascade`), constraints on
label/confidence/source, indexes on `created_at`, `predicted_label`, `model_version`, `feedback.prediction_id`,
**RLS enabled with no public policies**, server-side service-role key only, prediction rows inserted in
bounded chunks (default 500), and feedback linked by returned UUID.

**Rationale.** RLS-on/no-policy means the anon key cannot read or write the tables at all; only the server
key can, and it never reaches the browser. Bounded chunks keep large CSV uploads from producing a single
oversized request and let the app report exactly how many rows were confirmed.

**Trade-off.** The service-role key is a high-value secret in the hosting environment; there is no
per-user row ownership model; and bulk writes are not transactional across chunks, so a failure is
*partial*, not atomic.

**Handling of that trade-off.** The application never silently drops a write: full success shows a count,
partial failure raises `PartialWriteError` with the confirmed count and the already-persisted rows, and a
connection/configuration failure warns that results are not guaranteed to be stored. Supabase calls use
`.insert(...).execute()` without chaining `.select()` (unsupported by this client version).

## D13. Analytics scope

**Decision.** Live Analytics reads a UTC date range with bounded pagination (`SUPABASE_PAGE_SIZE`,
`ANALYTICS_MAX_ROWS`), renders a **daily bar chart** of prediction counts, a predicted-label bar chart and
a model-version bar chart, and warns visibly when the row cap truncates the range.

**Rationale.** Daily bins are legible for small volumes; bounded pagination prevents an unbounded query
from exhausting memory; an explicit truncation warning prevents silent under-counting.

**Trade-off.** The charts describe stored predictions, not model quality; a truncated range under-counts,
and per-request cost grows with range size.

## D14. Configuration and secrets

**Decision.** Resolve configuration from OS environment → Streamlit secrets → local `.env` (in that
order); convert `st.secrets` to a plain dict defensively; never log or display secret values.

**Rationale.** The same code must run locally with a `.env` and in Streamlit Cloud with app secrets, and
environment variables must be able to override a stale local file in CI or a shell session.

**Trade-off.** A developer can be surprised when an OS variable shadows `.env`. Documented in
`.env.example` and `reports/environment.md`.

## D15. Reproducibility and dependency policy

**Decision.** Target Python 3.12; pin 14 direct dependencies in `requirements.txt`; add
`requirements.lock` (universal + hash-pinned, 106 packages) as the exact-environment artifact; keep both.

**Rationale.** `xgboost==3.4.1` requires Python ≥3.12, so the interpreter version is not a preference. The
locked file makes installs bit-reproducible and hash-verified, while `requirements.txt` stays readable and
reviewable. Both the uv and pip installation paths were executed and the 34-test suite passed in each
(`reports/environment.md`).

**Trade-off.** The lock snapshots PyPI as of 2026-12-10, including transitive picks such as `scipy 1.18.1`
and `pydantic 2.14.4`; it is not guaranteed to match the exact environment used for the original training
run, which was never captured as a freeze. On the project owner's Windows machine, GPU PyTorch comes from
the cu128 index and therefore overrides the lock's PyPI source for the same pinned version — and no CUDA
claim is made from the GPU-less sandbox that generated the lock.

**Rejected.** Freezing every transitive dependency into `requirements.txt` (unreadable, discourages
maintained pins), loosening the pins to ranges (breaks artifact compatibility), and a conda environment
(extra toolchain for no gain here).

## D16. Testing and CI policy

**Decision.** Keep the suite offline and fast (34 tests, fakes for Supabase, a deterministic fake estimator,
no model download), and **do not add a CI workflow in Phase 5**.

**Rationale.** Offline tests run anywhere, including without credentials, which is why the suite could be
executed in this sandbox and on the project owner's machine. A CI workflow would need a multi-gigabyte
PyTorch install to add little coverage beyond what the local runs already provide.

**Trade-off.** No automated regression gate on pull requests; correctness depends on the documented test
command being run. Revisit in Phase 6 if the repository gains collaborators.

## D17. Artifact and data handling

**Decision.** Never commit datasets or model weights (`data/`, `models/`, `*.joblib`, `*.pt` gitignored);
publish the served model to Hugging Face Hub; never retrain or edit artifacts as part of a documentation
phase.

**Rationale.** Repositories stay small and cloneable, and artifacts get versioned separately from code.
Phase 5's changes are documentation plus the lockfile — the metrics in `reports/` are the recorded output
of the original runs and must not be regenerated to "tidy" them.

**Trade-off.** A reviewer cannot re-derive the metrics without the data and hours of training; the
repository therefore ships the artifact JSON and a written derivation path instead.

## D18. Documented limitations are part of the deliverable

**Decision.** Keep a limitations section in the README, the evaluation report and the handoff, and label
unverified claims explicitly (sandbox vs. user machine, measured vs. reported vs. hypothesis).

**Rationale.** The project's value depends on not overstating what was proven: GPU behaviour, Windows
installation and a live deployment are all outside what this repository can currently evidence.

**Trade-off.** The documentation is longer and looks less impressive than an unqualified success story.
That is intentional: reviewers can trust every number that is stated.
