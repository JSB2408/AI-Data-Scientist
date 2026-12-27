# Progress Log

## Setup
- Created project directory, Git repository, Python 3.12 virtual environment (`.venv`).
- Wrote `AGENTS.md`, `PLAN.md`, `requirements.txt`, `.gitignore`, `.env.example`, `pytest.ini`.
- Checked current docs for `google-genai` SDK (`response_schema` structured outputs) and Streamlit (`width="stretch"`).

## Phase 1: Skeleton & Upload UI
- Added `core/schemas.py` with Pydantic `RunState` (all Section 4 fields) and validated agent decision schemas.
- Added `core/data.py` with CSV/Excel loading, duplicate-header checks (before pandas renames), upload size limit, target/row/class validation, numeric-as-text & date detection, profiling (summaries only, no raw rows), and train/test splitting.
- Verified with `tests/test_phase1_data.py` (5/5 passed).

## Phase 2: Core ML Pipeline & Training
- Added `core/pipeline.py` with `NumericTextCleaner`, `IQRCapper`, `RareCategoryGrouper`, `DatePartExtractor`, `ColumnTransformer`, baseline/linear/RF/boosting estimators, CV selection, small `RandomizedSearchCV`, single holdout test evaluation, and feature importances.
- Verified binary, multiclass (numeric-as-text + missing), and regression (time split) beat baselines (`tests/test_phase2_pipeline.py`, 3/3 passed).

## Phase 3: Leakage Audit
- Added `core/audit.py` checking single-column leaks (ROC AUC ≥ 0.98, macro F1 ≥ 0.95, R² ≥ 0.95), ID-like columns (`_id` or near-unique non-continuous values), duplicate rows pre-split, train-vs-CV overfitting gaps, and date column time-split recommendations. Every finding includes evidence, action, and override hint.
- Verified with `tests/test_phase3_audit.py` (4/4 passed).

## Phase 4: Seven Agents, LLM Client, Orchestrator
- Added `agents/llm.py` as the sole module calling the Gemini API via `google-genai` (`GEMINI_API_KEY`, `GEMINI_MODEL`), stripping forbidden raw-row keys and treating metadata/problem text strictly as data.
- Added `agents/base.py` and all 7 agents (`framer`, `analyst`, `cleaner`, `feature`, `modeller`, `auditor`, `reporter`) with deterministic rule-based fallbacks.
- Added `orchestrator.py` enforcing train/test isolation, up to 2 leakage retry loops, and single final test scoring.
- Verified with `tests/test_phase4_agents.py` (4/4 passed, including broken JSON LLM, unknown column/model LLM, and strict test-set isolation assertions).

## Phase 5: Report, Charts, Downloads & Overrides
- Added `core/report.py` (model card, template summary, Markdown report, matplotlib figures) and `core/export.py` (joblib bytes, Markdown report, standalone zero-dependency training script).
- Added interactive override controls (keep flagged columns, force drop columns, force time-based split) in `app.py`.
- Verified exported script reproduces the exact holdout test score and baseline score (`tests/test_phase5_export.py`, 2/2 passed).

## Phase 6: Hardening, Sample Data, README & E2E Tests
- Completed full `app.py` with 25 MB upload limit, configurable row sampling (default 50,000 rows), `@st.cache_data` file caching, live agent decision log, leakage audit tab, model card, and downloads.
- Generated sample datasets in `data/` (`churn_with_leak.csv`, `housing_time_regression.csv`, `multiclass_messy.csv`).
- Wrote `README.md` and `tests/test_phase6_e2e.py` (including Streamlit `AppTest` smoke test).
- Fixed pandas `day_of_week` deprecation warning in `core/pipeline.py` and `core/export.py`.
- Full test suite passed: **22 passed** (0 failures). Stopping for user review before Phase 7 (deployment).

## Post-Selection Quick Wins
- Added permutation importance fallback in `core/pipeline.py` for models lacking `feature_importances_` / `coef_` (e.g. `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`), labeled clearly in `core/report.py` and `app.py`.
- Added `core/diagnostics.py`: binary training-OOF threshold & business cost optimization (F1, min cost, precision, recall), confusion matrix (binary & multiclass), ROC & PR curves, threshold tradeoff plots, regression RMSE/R²/MAPE/Median AE/Mean Bias + Actual-vs-Predicted & residual plots, worst-slice subgroup error analysis, diagnostic insights, and predicted-output visualizations.
- Added `core/predict.py`: training `input_schema` builder, scoring DataFrame validator (hard error on missing required columns; warnings for extra cols, high missingness, unseen categories, out-of-range numerics), and batch/single-row prediction with threshold support and confidence scores.
- Expanded `app.py` with **Diagnostics & Error Analysis** and **Predict on New Data** tabs (Batch Upload + Single-Row Form + downloadable CSV).
- Added `tests/test_quick_wins.py`. Full test suite passed: **28 passed, 0 failed**.

## Part 1 Real-World Fixes (Validated on Zomato-like Data)
- **Target Framing**: Fixed `agents/framer.py` to strip `Given ...` / `using ...` input clauses before matching targets and to detect derived binary threshold questions instead of guessing input columns like `Price range`. Added `core/data.py:derive_binary_target(...)` + UI **Build Derived Binary Target** expander (supports Stage 1 `rating > 0` and Stage 2 filtered `rating >= 3.5`).
- **Real-World Leakage & Audit**:
  - Added semantic post-outcome column detection (`Votes`, `Aggregate rating`, `Rating color`, `Rating text`, etc.) and UI **Known-at-Launch Gate**.
  - Added mixed-currency / scale warning (`Average Cost for two` + `Currency` / `Country Code`).
  - Added 2-column pairwise composite leakage detection in `core/audit.py` (catches `Cost + Country Code -> Price range`).
  - Fixed `agents/auditor.py` so dropped IDs, constants, >90% missing, and user-dropped columns are ALWAYS listed in Leakage Audit (no longer hidden).
  - Checked ALL non-baseline models for overfitting (`>= 0.08` medium, `>= 0.12` high for classification; `>= 0.20` medium, `>= 0.30` high for regression).
- **Feature Engineering & Speed**:
  - Added `MultiLabelTagEncoder` (comma-separated tag columns like `Cuisines` -> count + top 15 binary flags) and `GeoDensityTransformer` (`BallTree` haversine density 1km/5km/5th-nearest, training-only, self-excluding).
  - Tightened tuning budget (`max_iter=100, early_stopping=True` on `HistGradientBoosting*`, `n_estimators=100` on RF, `max_categories=30` on `OneHotEncoder`, `n_iter_search=4`). Kept standalone script exporter in sync.
- **Visualizations & Insights**:
  - Added `core/charts.py` with theme-aware interactive Altair charts (transparent backgrounds, hover tooltips, direct value labels, **Effect Direction** plot showing *how* the top driver moves the target).
  - Upgraded `agents/analyst.py` and `app.py` with structured **Insight Cards** naming exact constant columns, post-outcome risks, currency warnings, and auto-engineered features.
- Added `tests/test_part1_fixes.py`. Full test suite: **34 passed, 0 failed** (faster than previous 28-test run: 107.9s vs 126.8s).
