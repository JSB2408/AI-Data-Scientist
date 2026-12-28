# AI Data Scientist

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?logo=streamlit&logoColor=white)](https://aidatascientist.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-34%20Passed-14b8a6)](tests/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Try it live:** **[aidatascientist.streamlit.app](https://aidatascientist.streamlit.app/)**
>
> **Upload a CSV or Excel dataset, describe what you want to predict, and watch seven specialized AI agents frame, clean, engineer features, audit for data leakage, train models, diagnose errors, score new rows, and export a reproducible pipeline.**

Works **with Gemini (`google-genai`)** or **100% locally with no API key** using deterministic rule-based fallbacks.

---

## Table of Contents
- [Why This Project?](#why-this-project)
- [How It Works (7-Agent Architecture)](#how-it-works-7-agent-architecture)
- [Core Safeguards](#core-safeguards)
- [Key Features](#key-features)
- [Real-World Example: Two-Stage Prediction](#real-world-example-two-stage-prediction)
- [Quick Start](#quick-start)
- [Configuration (Optional Gemini API)](#configuration-optional-gemini-api)
- [Sample Datasets](#sample-datasets)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Deployment (Streamlit Community Cloud)](#deployment-streamlit-community-cloud)
- [Version 1 Scope & Roadmap](#version-1-scope--roadmap)
- [License](#license)

---

## Why This Project?

Most AutoML demos fit a model on whatever columns are uploaded and print a high accuracy score—quietly hiding **target leakage**, **ID overfitting**, **post-outcome columns**, **mixed currencies**, and **unreproducible notebooks**.

**AI Data Scientist** is built to behave like a disciplined data scientist:
- It separates **decision-making agents** from **deterministic execution code**—never executing LLM-generated code.
- It splits off the holdout test set **before** profiling, cleaning, feature engineering, or auditing.
- It actively hunts for both obvious and subtle leakage, explains *what* was removed and *why*, and lets you override decisions transparently.
- It delivers interactive dark-theme diagnostics, live new-data scoring, a trained `model.joblib` pipeline, and a standalone Python script that reproduces the **exact holdout score**.

---

## How It Works (7-Agent Architecture)

```mermaid
flowchart LR
    U[CSV / Excel + Problem] --> F[1. Framer]
    F --> S[(Holdout Split)]
    S --> A[2. Analyst]
    A --> C[3. Cleaner]
    C --> FE[4. Feature]
    FE --> M[5. Modeller]
    M --> AU[6. Auditor]
    AU -- "Leak detected (max 2 retries)" --> FE
    AU -- "Clean" --> T[Single Test Evaluation]
    T --> R[7. Reporter]
    R --> O[Dashboard + Diagnostics + Exports]
```

| # | Agent | What It Decides | What Code Executes (`core/`) | Fallback Without API Key |
| --- | --- | --- | --- | --- |
| 1 | **Framer** | Target column, task type (`binary`, `multiclass`, `regression`), optional time column | Validates target, drops missing-target rows & exact duplicates; ignores input-feature phrases like *"Given its..."* | Matches target in the prediction clause, else prompts the user |
| 2 | **Analyst** | Up to 5 insights & structured **Insight Cards** | Profiles training data only (distributions, correlations, missingness, post-outcome & currency warnings) | Template cards naming exact columns & risks |
| 3 | **Cleaner** | Imputation, outlier clipping, rare-category grouping, type repair | Builds unfitted scikit-learn `Pipeline` (`SimpleImputer`, `IQRCapper`, `RareCategoryGrouper`, `NumericTextCleaner`, `DatePartExtractor`) | Median numeric fill, `"missing"` category fill, IQR clip on heavy outliers |
| 4 | **Feature** | Columns to exclude | Always drops IDs, constants, >90% missing, user overrides, and auditor-blocked leaks | Deterministic rules only |
| 5 | **Modeller** | Candidate models to evaluate | Cross-validates Baseline, Linear (`LogisticRegression` / `Ridge`), `RandomForest`, and `HistGradientBoosting`; tunes winner with `RandomizedSearchCV` | Tries all candidate models |
| 6 | **Auditor** | Fixed deterministic rules *(never calls LLM)* | Single-column & pairwise leakage, IDs, duplicates, post-outcome warnings, mixed-currency checks, overfitting gaps across all models | Same |
| 7 | **Reporter** | Plain-English summary & recommendations | Builds model card, Markdown report, interactive Altair charts, and standalone script | Template summary from verified metrics |

**Evaluation Metrics** (always compared against a Dummy baseline):
- **Binary classification:** ROC AUC
- **Multiclass classification (up to 20 classes):** Macro F1
- **Regression:** Mean Absolute Error (MAE), plus RMSE, R², MAPE, Median AE, and Mean Bias in Diagnostics

---

## Core Safeguards

1. **Zero LLM code execution** — Agents return structured JSON only; functions in `core/` execute everything.
2. **Schema & name validation** — Every LLM response is validated with Pydantic against real column names and allowed model keys.
3. **Full offline fallback** — Every agent has a deterministic rule-based fallback; the app runs completely without an API key.
4. **Split before fitting** — The holdout test set is separated before profiling, cleaning, encoding, tag parsing, geo density, or selection.
5. **Single holdout evaluation** — Model selection and leakage auditing use training cross-validation only; the test set is scored **once** at the end.
6. **Privacy-by-design prompts** — Only column names and summary statistics are sent to the LLM—**never raw rows**. User text and column names are treated strictly as untrusted data.
7. **Secret hygiene** — API keys come from `.env` or Streamlit secrets and are never logged or committed.
8. **Friendly error handling** — Users see clear plain-English validation messages, never raw tracebacks.

---

## Key Features

### Interactive Dashboard & Theme-Aware Charts (Altair)
- **Executive Summary & Named Insight Cards** flagging imbalanced targets, exact constant/empty/high-missing columns, possible post-outcome leakage, mixed-currency risks, top driver share, and auto-engineered features.
- **Train vs. CV Leaderboard Chart** with hover tooltips showing Train–CV overfitting gap and CV standard deviation.
- **Top Predicted Drivers Chart** supporting both model-native importances (`RandomForest`, linear) and **training-data permutation importance** (`HistGradientBoosting`).
- **Effect Direction Plot** showing *how* the top driver moves the target (not just how much).

### Leakage & Overfitting Audit (Always Visible)
- **Single-column leakage** (`ROC AUC ≥ 0.98`, `Macro F1 ≥ 0.95`, or `R² ≥ 0.95` on training CV)
- **Pairwise (2-column) composite leakage** (e.g., `Average Cost for two + Country Code → Price range`)
- **Post-outcome column warnings** (`Votes`, `Aggregate rating`, `Rating color`, `Rating text`, etc.) + a **Known-at-Launch Gate**
- **Mixed-currency / scale warnings** when cost/price columns coexist with multiple currencies or countries
- **ID-like & constant columns** (always surfaced in the Audit tab even when dropped early)
- **Overfitting gaps** checked across *every* non-baseline model (classification `≥ 0.08` medium / `≥ 0.12` high; regression `≥ 20%` medium / `≥ 30%` high)
- Every finding states the **column**, **evidence**, **action**, and **how to override it**

### Smart Real-World Feature Engineering
- **Numeric-as-text repair** (strips `$`, `€`, `£`, commas, `%`, spaces)
- **Date part extraction** (year, month, day, day of week, weekend flag, ordinal day) + optional **chronological time-based split & `TimeSeriesSplit` CV**
- **Multi-label tag encoding** (`MultiLabelTagEncoder`) — parses comma-separated columns like `Cuisines` into tag count + top binary indicators
- **Geospatial competition density** (`GeoDensityTransformer`) — training-only haversine `BallTree` computing nearby venue counts (1 km, 5 km) and distance to the 5th nearest venue, excluding self on training rows

### Post-Selection Diagnostics & Error Analysis
- **Binary:** Training-OOF **decision threshold & business cost tuner** (optimize for F1, Min Cost, Precision, or Recall with custom FP/FN costs), Confusion Matrix, ROC & Precision–Recall curves, and tradeoff charts.
- **Multiclass:** Accuracy, Macro F1, Weighted F1, interactive Confusion Matrix, and per-class metrics table.
- **Regression:** MAE, RMSE, R², MAPE (zero-safe), Median AE, Mean Bias, Actual vs. Predicted, Residuals Histogram, and Residuals vs. Predicted.
- **Worst-Slice Error Analysis:** Automatically surfaces categorical subgroups and numeric quartiles where error is significantly worse than the overall average.

### Predict on New Data & Reproducible Exports
- **Batch Upload (CSV / Excel):** Validates incoming data against the training schema—raising clear errors for missing required columns and warning on extra columns, high missingness, unseen categories, and out-of-range numeric values. Displays predicted output distributions, top-feature scatter plots, confidence scores, and downloadable `predictions_<target>.csv`.
- **Single-Row Form:** Dynamically generated from the training schema with instant prediction and class-probability bar chart.
- **Downloads:**
  - `model.joblib` — complete fitted scikit-learn `Pipeline`
  - `run_report.md` — full Markdown report with summary, CV results, audit findings, model card, and decision log
  - `train_model.py` — standalone Python script with zero repo dependencies, verified to reproduce the exact holdout score

---

## Real-World Example: Two-Stage Prediction

Using a restaurant dataset (e.g., Zomato) where a founder wants to predict outcomes *before opening*:

1. Open **Build Derived Binary Target**:
   - **Run 1 (*Will it get rated at all?*):** `Aggregate rating > 0` → `is_rated`
   - **Run 2 (*If rated, will it score ≥ 3.5?*):** `Aggregate rating >= 3.5` → `high_rating` *(check "Filter to rows where `Aggregate rating > 0` first")*
2. Open **Override Controls / Known-at-Launch Gate** and drop post-outcome fields flagged automatically: `Votes`, `Rating color`, `Rating text`.
3. Click **Run AI Data Scientist** — the app automatically parses `Cuisines`, computes nearby venue density from `Latitude`/`Longitude`, flags `Switch to order menu` (constant) and `Restaurant ID` (ID), warns about mixed currencies in `Average Cost for two`, evaluates models, optimizes the decision threshold on training OOF CV, and lets you score new candidate locations.

---

## Quick Start

### Prerequisites
- Python **3.11+** (3.12 recommended)

### Local Setup

```bash
git clone https://github.com/JSB2408/AI-Data-Scientist.git
cd AI-Data-Scientist

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Configuration (Optional Gemini API)

The app works **fully out of the box without any API key** using deterministic rule-based fallbacks.

To enable Gemini-powered agent decisions:
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your credentials:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

> **Note:** On Streamlit Community Cloud, set these under **App Settings → Secrets** in TOML format instead of committing `.env`.

---

## Sample Datasets

Ready-to-run sample datasets live in `data/`:

| File | Scenario | What It Demonstrates |
| --- | --- | --- |
| `data/churn_with_leak.csv` | Binary classification | Catches and removes a planted target leak (`churn_status_after_cancel`), ID column, constant, empty column, and exact duplicate rows |
| `data/housing_time_regression.csv` | Regression with dates | Chronological time-based split & `TimeSeriesSplit` CV, comma-formatted numeric text repair, missing values |
| `data/multiclass_messy.csv` | 3-class classification | Currency-formatted numbers as text, 100% empty column, >90% missing column |

---

## Project Structure

```text
AI-Data-Scientist/
├── app.py                   # Streamlit UI only (no ML logic)
├── orchestrator.py          # Coordinates the 7 agents + leakage retry loop
├── agents/
│   ├── base.py              # Base Agent class (LLM validation & logging)
│   ├── llm.py               # Sole module calling the Gemini API (google-genai)
│   ├── framer.py            # Target, task type & time column selection
│   ├── analyst.py           # Profile summary, insights & Insight Cards
│   ├── cleaner.py           # Imputation, outlier & rare-category strategy
│   ├── feature.py           # ID/constant/missing/leak exclusion rules
│   ├── modeller.py          # Candidate model selection & CV training
│   ├── auditor.py           # Deterministic leakage & overfitting audit
│   └── reporter.py          # Plain-English summary & recommendations
├── core/
│   ├── schemas.py           # Pydantic RunState & validated agent schemas
│   ├── data.py              # Loading, validation, profiling, splitting, derived targets
│   ├── pipeline.py          # Transformers, ColumnTransformer, training, permutation importance
│   ├── audit.py             # Single/pairwise leak, ID, post-outcome, currency & overfit checks
│   ├── diagnostics.py       # OOF threshold tuning, regression metrics, worst-slice analysis
│   ├── charts.py            # Theme-aware interactive Altair visualizations
│   ├── predict.py           # Schema validation & batch/single-row scoring
│   ├── report.py            # Model card, Markdown report & matplotlib fallbacks
│   └── export.py            # joblib model, report & standalone training script generator
├── data/                    # Sample CSV datasets
├── tests/                   # Automated pytest suite (34 tests)
├── .streamlit/config.toml   # Dark theme + 25 MB upload limit
├── AGENTS.md                # Non-negotiable engineering rules
├── requirements.txt         # Python dependencies
└── .env.example             # Environment variable template
```

---

## Testing

Run the full automated suite (34 tests covering data validation, pipelines, leakage auditing, broken/adversarial LLM fallbacks, strict train/test isolation, exact script score reproduction, diagnostics, predictions, and Streamlit `AppTest` startup):

```bash
pytest
```

---

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (public repo for the free tier).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub**.
3. Configure:
   - **Repository:** `JSB2408/AI-Data-Scientist`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** `3.12` *(under Advanced settings)*
4. *(Optional)* Add `GEMINI_API_KEY` and `GEMINI_MODEL` in **Secrets**.
5. Click **Deploy**.

Upload limits default to **25 MB** (`.csv`, `.xlsx`, `.xls`) with deterministic row sampling at **50,000 rows** (adjustable in the sidebar).

---

## Version 1 Scope & Roadmap

**In scope (v1):** Tabular binary classification, multiclass classification (up to 20 classes), and regression.

**Planned next:**
- Location / Scenario Comparator tab (rank locations side-by-side for the same concept)
- Chained two-stage hurdle probability mode (`P(stage 1) × P(stage 2 | stage 1)`)
- Run comparison history / MLflow experiment tracking & step-level partial reruns
- FastAPI prediction service with Docker & API keys
- Data drift monitoring (PSI / KS tests) & SHAP local waterfall explanations

---

## License

Released under the [MIT License](LICENSE).
