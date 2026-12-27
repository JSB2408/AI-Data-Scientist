"""Deterministic leakage and overfitting audit checks (training data ONLY)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.data import detect_date_columns, detect_numeric_text_columns
from core.pipeline import NumericTextCleaner
from core.schemas import AuditFinding, CVResult, SplitStrategy, TaskType

LEAK_ROC_AUC_THRESHOLD = 0.98
LEAK_MACRO_F1_THRESHOLD = 0.95
LEAK_R2_THRESHOLD = 0.95
OVERFIT_GAP_CLF = 0.12
OVERFIT_REL_GAP_REG = 0.30

_ID_NAME_RE = re.compile(r"(^id$|_id$|^uuid$|^guid$|_uuid$|_guid$)", re.IGNORECASE)


def _is_id_name(col: str) -> bool:
    return bool(_ID_NAME_RE.search(col.strip()))


def _is_id_like_values(series: pd.Series, is_date: bool = False) -> tuple[bool, float]:
    """Return (is_id_like, unique_ratio). Avoid flagging continuous float measurements."""
    if is_date:
        return False, 0.0
    non_null = series.dropna()
    n = len(non_null)
    if n < 20:
        return False, 0.0
    n_unique = non_null.nunique()
    ratio = float(n_unique / n)

    if pd.api.types.is_float_dtype(non_null):
        vals = non_null.to_numpy()
        is_int_like = np.all(np.isfinite(vals)) and np.all(np.equal(np.mod(vals, 1), 0))
        if not is_int_like:
            return False, ratio
        return (ratio >= 0.98), ratio

    if pd.api.types.is_integer_dtype(non_null):
        return (ratio >= 0.98), ratio

    if pd.api.types.is_object_dtype(non_null) or pd.api.types.is_string_dtype(non_null):
        return (ratio >= 0.98), ratio

    return False, ratio


def detect_id_columns(
    X: pd.DataFrame,
    date_cols: list[str] | None = None,
) -> dict[str, str]:
    """Detect ID-like columns by name or near-unique integer/string values."""
    date_set = set(date_cols or [])
    flagged: dict[str, str] = {}
    for col in X.columns:
        if _is_id_name(col):
            flagged[col] = f"Column name '{col}' matches an ID pattern (e.g. ends with '_id')."
            continue
        is_id, ratio = _is_id_like_values(X[col], is_date=(col in date_set))
        if is_id:
            flagged[col] = (
                f"{ratio * 100:.1f}% of non-missing values are unique ({X[col].nunique(dropna=True)} / {X[col].notna().sum()}), indicating an identifier."
            )
    return flagged


def _make_audit_cv(y_train: pd.Series, task: TaskType, split_strategy: SplitStrategy, random_state: int = 42) -> Any:
    if split_strategy == "time":
        n_splits = max(2, min(4, len(y_train) // 15))
        return TimeSeriesSplit(n_splits=n_splits)
    if task in ("binary", "multiclass"):
        min_class = int(y_train.astype(str).value_counts().min())
        n_splits = max(2, min(4, min_class))
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_splits = max(2, min(4, len(y_train) // 10))
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _single_column_cv_score(
    series: pd.Series,
    y_train: pd.Series,
    task: TaskType,
    cv: Any,
    is_numeric_text: bool = False,
) -> float | None:
    """Compute cross-validated predictive power of a single column on training data only."""
    col_df = pd.DataFrame({"__col__": series})
    is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

    if task == "binary":
        scoring = "roc_auc"
    elif task == "multiclass":
        scoring = "f1_macro"
    else:
        scoring = "r2"

    # Skip near-empty columns
    if series.notna().sum() < 10 or series.nunique(dropna=True) < 2:
        return None

    candidate_pipes: list[Pipeline] = []
    if is_num or is_numeric_text:
        base_steps: list[tuple[str, Any]] = []
        if is_numeric_text:
            base_steps.append(("clean", NumericTextCleaner()))
        base_steps.append(("imputer", SimpleImputer(strategy="median", keep_empty_features=True)))

        if task in ("binary", "multiclass"):
            candidate_pipes.append(
                Pipeline(base_steps + [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=500))])
            )
            candidate_pipes.append(
                Pipeline(base_steps + [("model", DecisionTreeClassifier(max_depth=4, random_state=42))])
            )
        else:
            candidate_pipes.append(
                Pipeline(base_steps + [("scaler", StandardScaler()), ("model", Ridge(alpha=1e-4))])
            )
            candidate_pipes.append(
                Pipeline(base_steps + [("model", DecisionTreeRegressor(max_depth=5, random_state=42))])
            )
    else:
        # Categorical single-column check
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True, max_categories=50)),
        ]
        if task in ("binary", "multiclass"):
            candidate_pipes.append(
                Pipeline(cat_steps + [("model", LogisticRegression(max_iter=500))])
            )
            candidate_pipes.append(
                Pipeline(cat_steps + [("model", DecisionTreeClassifier(max_depth=5, random_state=42))])
            )
        else:
            candidate_pipes.append(
                Pipeline(cat_steps + [("model", Ridge(alpha=1e-2))])
            )

    best: float | None = None
    for pipe in candidate_pipes:
        try:
            scores = cross_val_score(pipe, col_df, y_train, cv=cv, scoring=scoring, n_jobs=1)
            mean_score = float(np.nanmean(scores))
            if np.isfinite(mean_score):
                if best is None or mean_score > best:
                    best = mean_score
        except Exception:
            continue
    return best


def run_leakage_audit(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: TaskType,
    split_strategy: SplitStrategy = "stratified",
    duplicates_removed: int = 0,
    cv_results: list[CVResult] | None = None,
    best_model_name: str | None = None,
    date_cols: list[str] | None = None,
    numeric_text_cols: list[str] | None = None,
    keep_overrides: set[str] | None = None,
    already_dropped: set[str] | None = None,
    random_state: int = 42,
) -> tuple[list[AuditFinding], list[str]]:
    """Run all deterministic leakage & overfitting checks on training data ONLY.

    Returns:
        (findings, newly_blocked_columns)
    """
    keep_overrides = keep_overrides or set()
    already_dropped = already_dropped or set()
    detected_dates = date_cols if date_cols is not None else detect_date_columns(X_train)
    detected_num_text = (
        numeric_text_cols if numeric_text_cols is not None else detect_numeric_text_columns(X_train)
    )
    num_text_set = set(detected_num_text)
    date_set = set(detected_dates)

    findings: list[AuditFinding] = []
    newly_blocked: list[str] = []

    # 1. Duplicate rows check
    if duplicates_removed > 0:
        findings.append(
            AuditFinding(
                column=None,
                check="Duplicate rows",
                severity="medium",
                evidence=f"Found and removed {duplicates_removed:,} exact duplicate row(s) before splitting train and test sets.",
                action="info",
                action_label="Removed before split",
                override_hint="Automatic protection against train/test overlap; no override needed.",
                blocked=False,
            )
        )

    # 2. Date column / time-based split recommendation
    if detected_dates and split_strategy != "time":
        col_list = ", ".join(f"'{c}'" for c in detected_dates[:3])
        findings.append(
            AuditFinding(
                column=detected_dates[0],
                check="Date column detected",
                severity="info",
                evidence=f"Detected date column(s): {col_list}. A random split may leak future information into training.",
                action="recommend_time_split",
                action_label="Offer time-based split",
                override_hint="Select a Time Column and enable 'Use time-based split' in Controls, then rerun.",
                blocked=False,
            )
        )
    elif detected_dates and split_strategy == "time":
        findings.append(
            AuditFinding(
                column=detected_dates[0],
                check="Time-based split active",
                severity="info",
                evidence=f"Using chronological train/test split and TimeSeriesSplit CV on '{detected_dates[0]}'.",
                action="info",
                action_label="Protected",
                override_hint="Turn off 'Use time-based split' in Controls to switch back to random/stratified splitting.",
                blocked=False,
            )
        )

    # 3. ID-like columns
    id_cols = detect_id_columns(X_train, date_cols=detected_dates)
    for col, evidence in id_cols.items():
        if col in already_dropped:
            continue
        is_kept = col in keep_overrides
        findings.append(
            AuditFinding(
                column=col,
                check="ID-like column",
                severity="medium" if not is_kept else "info",
                evidence=evidence,
                action="drop" if not is_kept else "warn",
                action_label="Blocked" if not is_kept else "Kept by override",
                override_hint=(
                    f"Add '{col}' to 'Keep flagged columns' in Overrides and rerun if it carries real signal."
                    if not is_kept
                    else f"Remove '{col}' from 'Keep flagged columns' in Overrides to block it again."
                ),
                blocked=not is_kept,
            )
        )
        if not is_kept and col not in newly_blocked:
            newly_blocked.append(col)

    # 4. Single-column target leakage check (training CV only)
    if task == "binary":
        threshold = LEAK_ROC_AUC_THRESHOLD
        metric_label = "ROC AUC"
    elif task == "multiclass":
        threshold = LEAK_MACRO_F1_THRESHOLD
        metric_label = "Macro F1"
    else:
        threshold = LEAK_R2_THRESHOLD
        metric_label = "R²"

    cv = _make_audit_cv(y_train, task, split_strategy, random_state=random_state)
    for col in X_train.columns:
        if col in already_dropped or col in newly_blocked or col in date_set:
            continue
        # Skip raw ID columns we already checked if kept by override? Still score them if kept so user sees risk.
        score = _single_column_cv_score(
            X_train[col],
            y_train,
            task=task,
            cv=cv,
            is_numeric_text=(col in num_text_set),
        )
        if score is not None and score >= threshold:
            is_kept = col in keep_overrides
            findings.append(
                AuditFinding(
                    column=col,
                    check="Single-column leakage",
                    severity="high",
                    evidence=(
                        f"Column '{col}' alone achieved {metric_label} = {score:.4f} on training CV "
                        f"(threshold >= {threshold:.2f}). This strongly indicates target leakage or a post-outcome feature."
                    ),
                    action="drop" if not is_kept else "warn",
                    action_label="Blocked (leakage)" if not is_kept else "Kept by override (risky)",
                    override_hint=(
                        f"If '{col}' is genuinely available before prediction time, add it to 'Keep flagged columns' in Overrides and rerun."
                        if not is_kept
                        else f"Remove '{col}' from 'Keep flagged columns' in Overrides to block this leak again."
                    ),
                    blocked=not is_kept,
                    score=round(score, 4),
                )
            )
            if not is_kept and col not in newly_blocked:
                newly_blocked.append(col)

    # 5. Train vs CV overfitting gap check
    if cv_results:
        chosen = None
        if best_model_name:
            tuned_matches = [r for r in cv_results if r.is_tuned and r.model_name.startswith(best_model_name)]
            if tuned_matches:
                chosen = tuned_matches[-1]
            else:
                matches = [r for r in cv_results if r.model_name == best_model_name]
                if matches:
                    chosen = matches[-1]
        if chosen is None:
            non_base = [r for r in cv_results if not r.is_baseline]
            if non_base:
                chosen = non_base[-1]

        if chosen is not None:
            if chosen.higher_is_better:
                gap = chosen.train_score - chosen.cv_score
                if gap >= OVERFIT_GAP_CLF:
                    findings.append(
                        AuditFinding(
                            column=None,
                            check="Overfitting gap",
                            severity="medium",
                            evidence=(
                                f"'{chosen.model_name}' scored {chosen.train_score:.4f} on train vs "
                                f"{chosen.cv_score:.4f} on CV (gap = {gap:.4f} >= {OVERFIT_GAP_CLF:.2f})."
                            ),
                            action="warn",
                            action_label="Warning",
                            override_hint="Consider dropping high-cardinality/noisy columns in Overrides or gathering more training rows.",
                            blocked=False,
                            score=round(gap, 4),
                        )
                    )
            else:
                if chosen.cv_score > chosen.train_score and chosen.cv_score > 0:
                    rel_gap = (chosen.cv_score - chosen.train_score) / chosen.cv_score
                    if rel_gap >= OVERFIT_REL_GAP_REG:
                        findings.append(
                            AuditFinding(
                                column=None,
                                check="Overfitting gap",
                                severity="medium",
                                evidence=(
                                    f"'{chosen.model_name}' MAE was {chosen.train_score:.4f} on train vs "
                                    f"{chosen.cv_score:.4f} on CV ({rel_gap * 100:.1f}% higher error on CV)."
                                ),
                                action="warn",
                                action_label="Warning",
                                override_hint="Consider removing noisy columns in Overrides or gathering more training rows.",
                                blocked=False,
                                score=round(rel_gap, 4),
                            )
                        )

    return findings, newly_blocked
