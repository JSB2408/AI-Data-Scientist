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

from core.data import (
    detect_date_columns,
    detect_mixed_currency_warnings,
    detect_numeric_text_columns,
    detect_post_outcome_columns,
)
from core.pipeline import NumericTextCleaner
from core.schemas import AuditFinding, CVResult, SplitStrategy, TaskType

LEAK_ROC_AUC_THRESHOLD = 0.98
LEAK_MACRO_F1_THRESHOLD = 0.95
LEAK_R2_THRESHOLD = 0.95
PAIR_LEAK_HIGH_CLF_F1 = 0.92
PAIR_LEAK_HIGH_BIN_AUC = 0.98
PAIR_LEAK_HIGH_REG_R2 = 0.95
OVERFIT_GAP_CLF_MED = 0.08
OVERFIT_GAP_CLF_HIGH = 0.12
OVERFIT_REL_GAP_REG_MED = 0.20
OVERFIT_REL_GAP_REG_HIGH = 0.30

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


def _pair_column_cv_score(
    df_pair: pd.DataFrame,
    y_train: pd.Series,
    task: TaskType,
    cv: Any,
    numeric_text_set: set[str],
) -> float | None:
    """Estimate CV predictive power of a 2-column pair (e.g. Cost + Currency -> Price range)."""
    from sklearn.compose import ColumnTransformer

    num_cols = []
    nt_cols = []
    cat_cols = []
    for c in df_pair.columns:
        if c in numeric_text_set:
            nt_cols.append(c)
        elif pd.api.types.is_numeric_dtype(df_pair[c]) and not pd.api.types.is_bool_dtype(df_pair[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols))
    if nt_cols:
        transformers.append(("nt", Pipeline([("clean", NumericTextCleaner()), ("imp", SimpleImputer(strategy="median", keep_empty_features=True))]), nt_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True, max_categories=30))]), cat_cols))
    if not transformers:
        return None

    scoring = "roc_auc" if task == "binary" else ("f1_macro" if task == "multiclass" else "r2")
    model = (
        DecisionTreeClassifier(max_depth=6, random_state=42)
        if task in ("binary", "multiclass")
        else DecisionTreeRegressor(max_depth=6, random_state=42)
    )
    pipe = Pipeline([("pre", ColumnTransformer(transformers=transformers)), ("model", model)])
    try:
        scores = cross_val_score(pipe, df_pair, y_train, cv=cv, scoring=scoring, n_jobs=1)
        mean_score = float(np.nanmean(scores))
        return mean_score if np.isfinite(mean_score) else None
    except Exception:
        return None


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

    # 3. ID-like columns (ALWAYS surface, even if FeatureAgent already dropped them)
    id_cols = detect_id_columns(X_train, date_cols=detected_dates)
    for col, evidence in id_cols.items():
        is_kept = col in keep_overrides
        was_dropped = col in already_dropped
        findings.append(
            AuditFinding(
                column=col,
                check="ID-like column",
                severity="medium" if not is_kept else "info",
                evidence=evidence,
                action="drop" if not is_kept else "warn",
                action_label="Blocked (ID)" if not is_kept else "Kept by override",
                override_hint=(
                    f"Add '{col}' to 'Keep flagged columns' in Overrides and rerun if it carries real signal."
                    if not is_kept
                    else f"Remove '{col}' from 'Keep flagged columns' in Overrides to block it again."
                ),
                blocked=not is_kept,
            )
        )
        if not is_kept and not was_dropped and col not in newly_blocked:
            newly_blocked.append(col)

    # 4. Semantic post-outcome column warnings (e.g. Votes, Aggregate rating, Rating color/text)
    active_cols = [c for c in X_train.columns if c not in already_dropped and c not in newly_blocked]
    for col in detect_post_outcome_columns(active_cols):
        findings.append(
            AuditFinding(
                column=col,
                check="Possible post-outcome feature",
                severity="high",
                evidence=(
                    f"Column '{col}' looks like a post-launch or outcome measurement "
                    "(e.g. ratings, votes, review counts, cancellation status). "
                    "If you are predicting before launch, this leaks future information."
                ),
                action="warn",
                action_label="Review / confirm",
                override_hint=(
                    f"Uncheck '{col}' in 'Known at prediction time' or add it to 'Force drop columns' in Overrides, then rerun."
                ),
                blocked=False,
            )
        )

    # 5. Mixed-currency / unit warnings
    for msg in detect_mixed_currency_warnings(X_train[active_cols]):
        findings.append(
            AuditFinding(
                column=None,
                check="Mixed currency / scale",
                severity="medium",
                evidence=msg,
                action="warn",
                action_label="Warning",
                override_hint="Normalize cost/price per currency before upload or drop mixed-scale columns in Overrides.",
                blocked=False,
            )
        )

    # 6. Single-column target leakage check (training CV only)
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
    single_scores: list[tuple[str, float]] = []
    for col in X_train.columns:
        if col in already_dropped or col in newly_blocked or col in date_set:
            continue
        score = _single_column_cv_score(
            X_train[col],
            y_train,
            task=task,
            cv=cv,
            is_numeric_text=(col in num_text_set),
        )
        if score is None:
            continue
        single_scores.append((col, score))
        if score >= threshold:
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

    # 7. Pairwise (2-column) composite leakage check (e.g. Average Cost for two + Country Code -> Price range)
    unblocked_single = [
        (c, s) for c, s in sorted(single_scores, key=lambda x: x[1], reverse=True)
        if c not in newly_blocked and c not in already_dropped
    ]
    pair_candidates = [c for c, _ in unblocked_single[:4]]
    unit_hints = [
        c for c in active_cols
        if c not in newly_blocked and re.search(r"(currency|country|code|unit)", c, re.IGNORECASE)
    ]
    for uc in unit_hints[:2]:
        if uc not in pair_candidates:
            pair_candidates.append(uc)

    pair_threshold = (
        PAIR_LEAK_HIGH_BIN_AUC if task == "binary"
        else (PAIR_LEAK_HIGH_CLF_F1 if task == "multiclass" else PAIR_LEAK_HIGH_REG_R2)
    )
    checked_pairs: set[tuple[str, str]] = set()
    for i, c1 in enumerate(pair_candidates):
        for c2 in pair_candidates[i + 1 :]:
            key = (c1, c2)
            if key in checked_pairs or c1 not in X_train.columns or c2 not in X_train.columns:
                continue
            checked_pairs.add(key)
            single_max = max(dict(single_scores).get(c1, 0.0), dict(single_scores).get(c2, 0.0))
            p_score = _pair_column_cv_score(
                X_train[[c1, c2]], y_train, task=task, cv=cv, numeric_text_set=num_text_set
            )
            if p_score is not None and p_score >= pair_threshold and (p_score - single_max) >= 0.04:
                findings.append(
                    AuditFinding(
                        column=f"{c1} + {c2}",
                        check="Pairwise composite leakage",
                        severity="high",
                        evidence=(
                            f"Together, '{c1}' + '{c2}' achieve {metric_label} = {p_score:.4f} on training CV "
                            f"(vs best single = {single_max:.4f}). The target may be directly derived from this pair."
                        ),
                        action="warn",
                        action_label="Review pair",
                        override_hint=(
                            f"If the target is defined from '{c1}' and '{c2}', drop one or both in Overrides, "
                            "or switch to a true outcome target."
                        ),
                        blocked=False,
                        score=round(p_score, 4),
                    )
                )

    # 8. Train vs CV overfitting gap check across ALL non-baseline models
    if cv_results:
        for res in cv_results:
            if res.is_baseline:
                continue
            if res.higher_is_better:
                gap = res.train_score - res.cv_score
                if gap >= OVERFIT_GAP_CLF_MED:
                    sev = "high" if gap >= OVERFIT_GAP_CLF_HIGH else "medium"
                    findings.append(
                        AuditFinding(
                            column=None,
                            check="Overfitting gap",
                            severity=sev,
                            evidence=(
                                f"'{res.model_name}' scored {res.train_score:.4f} on train vs "
                                f"{res.cv_score:.4f} on CV (gap = {gap:.4f} >= {OVERFIT_GAP_CLF_MED:.2f})."
                            ),
                            action="warn",
                            action_label="High overfitting" if sev == "high" else "Moderate overfitting",
                            override_hint="Drop noisy/high-cardinality columns in Overrides, tune regularization, or gather more training rows.",
                            blocked=False,
                            score=round(gap, 4),
                        )
                    )
            else:
                if res.cv_score > res.train_score and res.cv_score > 0:
                    rel_gap = (res.cv_score - res.train_score) / res.cv_score
                    if rel_gap >= OVERFIT_REL_GAP_REG_MED:
                        sev = "high" if rel_gap >= OVERFIT_REL_GAP_REG_HIGH else "medium"
                        findings.append(
                            AuditFinding(
                                column=None,
                                check="Overfitting gap",
                                severity=sev,
                                evidence=(
                                    f"'{res.model_name}' MAE was {res.train_score:.4f} on train vs "
                                    f"{res.cv_score:.4f} on CV ({rel_gap * 100:.1f}% higher error on CV)."
                                ),
                                action="warn",
                                action_label="High overfitting" if sev == "high" else "Moderate overfitting",
                                override_hint="Drop noisy/high-cardinality columns in Overrides or gather more training rows.",
                                blocked=False,
                                score=round(rel_gap, 4),
                            )
                        )

    return findings, newly_blocked
