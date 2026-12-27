# Implementation Plan — AI Data Scientist (v1)

## Architecture
- `app.py`: Streamlit UI only (upload, problem statement, selectors, live decision log, leakage audit & override controls, charts, downloads). No ML logic.
- `orchestrator.py`: Runs `Framer -> Analyst -> Cleaner -> [Feature -> Modeller -> Auditor] (up to 2 leakage retries) -> Reporter`.
- `agents/base.py`: Base `Agent` class handling rule-based fallback, LLM invocation, validation, decision logging.
- `agents/llm.py`: Sole module calling the Gemini API via `google-genai` (`GEMINI_MODEL`, `GEMINI_API_KEY`). Sanitizes prompts (no raw rows), handles JSON/schema errors cleanly.
- `agents/{framer,analyst,cleaner,feature,modeller,auditor,reporter}.py`: Seven decision-making agents with deterministic fallbacks.
- `core/schemas.py`: Pydantic models for `RunState`, agent decisions, `AuditFinding`, `CleaningPlan`, `CVResult`, `UserOverrides`.
- `core/data.py`: File loading (CSV/XLSX/XLS), validation (duplicate columns, empty/corrupt files, size limits, row sampling, min rows, target checks), duplicate removal, profiling, numeric-as-text detection, date column detection, train/test splitting (stratified / random / time-based).
- `core/pipeline.py`: Scikit-learn preprocessing & modeling pipelines (`DatePartExtractor`, `RareCategoryGrouper`, `NumericTextCleaner`, `ColumnTransformer`, baseline + linear + random forest + gradient boosting models), CV scoring, small `RandomizedSearchCV` on best model, single final test evaluation.
- `core/audit.py`: Deterministic leakage and overfitting audit (single-column predictive power AUC≥0.98 / macro F1≥0.95 / R²≥0.95, ID-like columns, duplicate rows, train-vs-CV overfitting gap, date column time-split recommendation).
- `core/report.py`: Structured summary, model card, decision log table, chart generation (matplotlib figures).
- `core/export.py`: Joblib model serialization, Markdown report export, and standalone Python training script generator that reproduces the exact pipeline and test score.
- `data/`: Sample CSV datasets for testing and quick demos.
- `tests/`: Automated pytest test suite covering every phase and all section 8 requirements.

## Phases
1. **Skeleton & Upload UI**: Directory layout, `core/schemas.py`, `core/data.py` loading/validation, `app.py` upload/preview/problem/selectors, clear error messages, tests.
2. **Core ML Pipeline & Training (no AI)**: Splits, cleaning transformers, preprocessing `ColumnTransformer`, baseline/linear/RF/boosting training with CV + small random search, single test score, tests verifying models beat baseline.
3. **Leakage Audit**: `core/audit.py` with all leakage/overfitting/ID/date/duplicate checks and override metadata, tests catching planted leaks and ID columns.
4. **Agents, LLM Client, Orchestrator**: `agents/llm.py`, `agents/base.py`, all 7 agents, `orchestrator.py` retry loop (max 2 retries on leaks), live decision log in UI, tests with missing key & broken/adversarial fake LLM.
5. **Report, Charts, Downloads & Overrides**: `core/report.py`, `core/export.py`, interactive overrides (keep/block flagged columns, force time split, rerun), downloadable joblib model, Markdown report, standalone training script verified to reproduce exact test score.
6. **Hardening & Review**: Upload limit (25 MB), row sampling (configurable, default max 50,000 rows), caching, `README.md`, sample datasets in `data/`, full section 8 verification + Streamlit `AppTest` smoke run. **STOP for user review.**
