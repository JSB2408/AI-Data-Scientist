"""Schema validation and batch/single-row scoring on new incoming data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from core.data import DataValidationError, coerce_numeric_text_series
from core.schemas import RunState


def build_input_schema(
    X_train: pd.DataFrame,
    features: list[str],
    numeric_text_cols: list[str] | None = None,
    date_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Capture expected feature columns, roles, ranges, and categories from training data ONLY."""
    num_text_set = set(numeric_text_cols or [])
    date_set = set(date_cols or [])
    col_specs: dict[str, dict[str, Any]] = {}

    for col in features:
        if col not in X_train.columns:
            continue
        s = X_train[col]
        if col in date_set or pd.api.types.is_datetime64_any_dtype(s):
            try:
                parsed = pd.to_datetime(s, errors="coerce", format="mixed").dropna()
            except (TypeError, ValueError):
                parsed = pd.to_datetime(s, errors="coerce").dropna()
            default_date = parsed.median().strftime("%Y-%m-%d") if not parsed.empty else "2025-01-01"
            col_specs[col] = {
                "role": "date",
                "min": parsed.min().strftime("%Y-%m-%d") if not parsed.empty else None,
                "max": parsed.max().strftime("%Y-%m-%d") if not parsed.empty else None,
                "default": default_date,
            }
        elif col in num_text_set:
            num = coerce_numeric_text_series(s).dropna()
            col_specs[col] = {
                "role": "numeric_text",
                "min": round(float(num.min()), 4) if not num.empty else 0.0,
                "max": round(float(num.max()), 4) if not num.empty else 0.0,
                "median": round(float(num.median()), 4) if not num.empty else 0.0,
                "default": str(round(float(num.median()), 2)) if not num.empty else "0",
            }
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            num = pd.to_numeric(s, errors="coerce").dropna()
            col_specs[col] = {
                "role": "numeric",
                "min": round(float(num.min()), 4) if not num.empty else 0.0,
                "max": round(float(num.max()), 4) if not num.empty else 0.0,
                "median": round(float(num.median()), 4) if not num.empty else 0.0,
                "default": round(float(num.median()), 4) if not num.empty else 0.0,
            }
        else:
            cats = s.dropna().astype(str)
            vc = cats.value_counts()
            top_cats = vc.head(100).index.tolist()
            col_specs[col] = {
                "role": "categorical",
                "categories": top_cats,
                "known_count": int(vc.size),
                "default": top_cats[0] if top_cats else "missing",
            }

    return {"features": list(col_specs.keys()), "columns": col_specs}


def validate_scoring_dataframe(
    df_new: pd.DataFrame,
    schema: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Validate new scoring data against the training input schema.

    Raises DataValidationError on empty input or missing required feature columns.
    Returns (warnings_list, validation_report_dict).
    """
    if df_new is None or df_new.empty:
        raise DataValidationError("The scoring file contains no rows to predict.")

    expected: list[str] = list(schema.get("features", []))
    col_specs: dict[str, dict[str, Any]] = schema.get("columns", {})
    present = set(df_new.columns)

    missing_cols = [c for c in expected if c not in present]
    if missing_cols:
        col_list = ", ".join(f"'{c}'" for c in missing_cols[:15])
        raise DataValidationError(
            f"Scoring file is missing {len(missing_cols)} required feature column(s): {col_list}."
        )

    extra_cols = [c for c in df_new.columns if c not in set(expected)]
    warnings: list[str] = []
    unseen_categories: dict[str, list[str]] = {}
    out_of_range: dict[str, str] = {}
    missing_values: dict[str, float] = {}

    if extra_cols:
        warnings.append(
            f"Ignored {len(extra_cols)} extra column(s) not used by the model: {', '.join(extra_cols[:6])}."
        )

    for col in expected:
        s = df_new[col]
        miss_pct = float(s.isna().mean() * 100.0)
        if miss_pct > 0:
            missing_values[col] = round(miss_pct, 1)
            if miss_pct >= 25.0:
                warnings.append(f"Column '{col}' has {miss_pct:.1f}% missing values (will be imputed).")

        spec = col_specs.get(col, {})
        role = spec.get("role")
        if role == "categorical":
            known = set(str(v) for v in spec.get("categories", []))
            if known:
                observed = set(s.dropna().astype(str).unique().tolist())
                unseen = sorted(observed - known)
                if unseen:
                    unseen_categories[col] = unseen[:10]
                    sample_u = ", ".join(f"'{v}'" for v in unseen[:5])
                    warnings.append(
                        f"Column '{col}' contains {len(unseen)} unseen category value(s) "
                        f"({sample_u}); safely mapped to fallback encoding."
                    )
        elif role in ("numeric", "numeric_text"):
            vals = (
                coerce_numeric_text_series(s).dropna()
                if role == "numeric_text"
                else pd.to_numeric(s, errors="coerce").dropna()
            )
            lo = spec.get("min")
            hi = spec.get("max")
            if not vals.empty and lo is not None and hi is not None:
                n_below = int((vals < lo).sum())
                n_above = int((vals > hi).sum())
                if n_below > 0 or n_above > 0:
                    out_of_range[col] = f"{n_below} below min ({lo}), {n_above} above max ({hi})"
                    warnings.append(
                        f"Column '{col}' has values outside training range [{lo}, {hi}] "
                        f"({out_of_range[col]})."
                    )

    report = {
        "rows": int(len(df_new)),
        "expected_features": len(expected),
        "extra_columns": extra_cols,
        "missing_values_pct": missing_values,
        "unseen_categories": unseen_categories,
        "out_of_range": out_of_range,
    }
    return warnings, report


def predict_dataframe(
    fitted_pipeline: Pipeline,
    df_new: pd.DataFrame,
    state: RunState,
    schema: dict[str, Any],
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, Any], list[str], dict[str, Any]]:
    """Validate, score, and summarize predictions on new data.

    Returns (scored_df, prediction_summary, warnings, validation_report).
    """
    warnings, report = validate_scoring_dataframe(df_new, schema)
    features = list(schema.get("features", state.features))
    X_score = df_new[features].copy()

    out = df_new.copy().reset_index(drop=True)
    pred_col = f"predicted_{state.target}"

    if state.task == "binary":
        model = fitted_pipeline.named_steps["model"]
        classes = [str(c) for c in model.classes_]
        proba = fitted_pipeline.predict_proba(X_score)
        pos_idx = 1 if len(classes) > 1 else 0
        neg_idx = 0 if pos_idx == 1 else 0
        pos_label = classes[pos_idx]
        neg_label = classes[neg_idx]
        pos_prob = proba[:, pos_idx]
        preds = np.where(pos_prob >= float(threshold), pos_label, neg_label)
        out[pred_col] = preds
        for idx, cls_name in enumerate(classes):
            out[f"prob_{cls_name}"] = np.round(proba[:, idx], 4)
        out["confidence"] = np.round(np.max(proba, axis=1), 4)

        vc = pd.Series(preds).value_counts()
        summary = {
            "rows_scored": len(out),
            "threshold_used": round(float(threshold), 3),
            "predicted_counts": {str(k): int(v) for k, v in vc.items()},
            "positive_class": pos_label,
            "positive_rate": round(float(np.mean(preds == pos_label)), 4),
            "avg_confidence": round(float(np.mean(out["confidence"])), 4),
            "low_confidence_rows": int((out["confidence"] < 0.65).sum()),
        }
    elif state.task == "multiclass":
        model = fitted_pipeline.named_steps["model"]
        classes = [str(c) for c in model.classes_]
        preds = fitted_pipeline.predict(X_score)
        out[pred_col] = [str(p) for p in preds]
        if hasattr(fitted_pipeline, "predict_proba"):
            proba = fitted_pipeline.predict_proba(X_score)
            for idx, cls_name in enumerate(classes):
                out[f"prob_{cls_name}"] = np.round(proba[:, idx], 4)
            out["confidence"] = np.round(np.max(proba, axis=1), 4)
            avg_conf = round(float(np.mean(out["confidence"])), 4)
            low_conf = int((out["confidence"] < 0.6).sum())
        else:
            avg_conf = None
            low_conf = 0
        vc = pd.Series(out[pred_col]).value_counts()
        summary = {
            "rows_scored": len(out),
            "predicted_counts": {str(k): int(v) for k, v in vc.items()},
            "avg_confidence": avg_conf,
            "low_confidence_rows": low_conf,
        }
    else:
        preds = np.asarray(fitted_pipeline.predict(X_score), dtype=float)
        out[pred_col] = np.round(preds, 4)
        summary = {
            "rows_scored": len(out),
            "mean": round(float(np.mean(preds)), 4),
            "median": round(float(np.median(preds)), 4),
            "min": round(float(np.min(preds)), 4),
            "max": round(float(np.max(preds)), 4),
            "std": round(float(np.std(preds)) if len(preds) > 1 else 0.0, 4),
        }

    return out, summary, warnings, report
