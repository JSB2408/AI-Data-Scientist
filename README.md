# AI Data Scientist

Upload a CSV or Excel dataset, describe your problem, and let **seven agents** frame it, analyze it, clean it, select features, train models, audit for leakage, and generate a reproducible report.

> **Version 1 scope:** Tabular binary classification, multiclass classification (up to 20 classes), and regression. Works **fully without an API key** using deterministic rule-based fallbacks.

## Non-Negotiable Safeguards
1. Agents decide; pure functions in `core/` execute (zero LLM-generated code execution).
2. Every LLM output is validated against a Pydantic schema and against real column/model names.
3. Every agent has a deterministic rule-based fallback.
4. The holdout test set is split **before** profiling, cleaning, feature selection, or auditing.
5. Model selection and the leakage audit use **training data cross-validation only**. The test set is scored **once**, at the end.
6. Only column names and summary statistics are ever sent to the LLM — never raw rows.
7. API keys come from `.env` or Streamlit secrets and are never logged or committed.
8. User-facing errors are plain-English messages, never raw tracebacks.

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

### Optional: Enable Gemini LLM Decisions
Copy `.env.example` to `.env` and fill in your key and model name:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Leave `GEMINI_API_KEY` empty to run in pure rule-based fallback mode.

## Sample Datasets (`data/`)
- `data/churn_with_leak.csv` — Binary churn prediction with a planted target-leak column, an ID column, duplicates, constants, and an empty column.
- `data/housing_time_regression.csv` — Regression with a date column (try **Use time-based split**), currency-formatted numeric text, and missing values.
- `data/multiclass_messy.csv` — 3-class classification with numeric values stored as text, an empty column, and heavy missing values.

## Running Tests

```bash
pytest
```

## Project Layout

```
app.py                 Streamlit UI only (no ML logic)
orchestrator.py        Coordinates the 7 agents + leakage retry loop (max 2 retries)
agents/base.py         Base Agent class
agents/llm.py          Sole module calling the Gemini API (google-genai SDK)
agents/{framer,analyst,cleaner,feature,modeller,auditor,reporter}.py
core/{data,pipeline,audit,report,export}.py
core/schemas.py        Pydantic models for RunState and agent decisions
data/                  Sample CSV datasets
tests/                 Automated pytest suite
```

## Exports
After each run you can download:
- **`model.joblib`** — the complete fitted scikit-learn `Pipeline`
- **`run_report.md`** — executive summary, CV table, leakage audit, model card, and decision log
- **`train_model.py`** — a standalone Python script that reproduces the exact holdout test score with zero dependency on this repo

## Hardening Defaults
- Upload limit: **25 MB** (`.csv`, `.xlsx`, `.xls`)
- Row sampling cap: **50,000 rows** (configurable in sidebar, deterministic seed)
- Cached file loading via `@st.cache_data`
