"""Post-selection diagnostics, threshold tuning (training OOF only), error slices, and visualizations."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline

from core.schemas import RunState, SplitStrategy, TaskType


def get_binary_classes_and_proba(
    fitted_pipeline: Pipeline,
    X: pd.DataFrame,
) -> tuple[list[str], str, np.ndarray]:
    """Return (classes, positive_class_label, positive_class_probabilities)."""
    model = fitted_pipeline.named_steps["model"]
    classes = [str(c) for c in model.classes_]
    pos_idx = 1 if len(classes) > 1 else 0
    pos_label = classes[pos_idx]
    proba = fitted_pipeline.predict_proba(X)[:, pos_idx]
    return classes, pos_label, np.asarray(proba, dtype=float)


def compute_binary_oof_proba(
    fitted_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    split_strategy: SplitStrategy = "stratified",
    random_state: int = 42,
) -> tuple[list[str], str, np.ndarray, pd.Series] | None:
    """Compute out-of-fold probabilities on training data ONLY for threshold optimization.

    Returns (classes, pos_label, oof_pos_proba, y_eval_aligned), or None if not feasible.
    For TimeSeriesSplit, uses only the folds covered by forward validation.
    """
    model = fitted_pipeline.named_steps["model"]
    classes = [str(c) for c in model.classes_]
    if len(classes) != 2:
        return None
    pos_idx = 1
    pos_label = classes[pos_idx]
    y_str = y_train.astype(str).reset_index(drop=True)
    X_reset = X_train.reset_index(drop=True)

    if split_strategy == "time":
        n_splits = max(2, min(5, len(y_str) // 15))
        splitter = TimeSeriesSplit(n_splits=n_splits)
        oof = np.full(len(y_str), np.nan, dtype=float)
        for tr_idx, va_idx in splitter.split(X_reset):
            if y_str.iloc[tr_idx].nunique() < 2:
                continue
            est = clone(fitted_pipeline)
            est.fit(X_reset.iloc[tr_idx], y_str.iloc[tr_idx])
            est_classes = [str(c) for c in est.named_steps["model"].classes_]
            idx = est_classes.index(pos_label) if pos_label in est_classes else 1
            oof[va_idx] = est.predict_proba(X_reset.iloc[va_idx])[:, idx]
        valid = np.isfinite(oof)
        if valid.sum() < 10 or y_str.iloc[valid].nunique() < 2:
            return None
        return classes, pos_label, oof[valid], y_str.iloc[valid].reset_index(drop=True)

    min_class = int(y_str.value_counts().min())
    n_splits = max(2, min(5, min_class))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    try:
        est = clone(fitted_pipeline)
        proba_all = cross_val_predict(est, X_reset, y_str, cv=cv, method="predict_proba", n_jobs=1)
        return classes, pos_label, np.asarray(proba_all[:, pos_idx], dtype=float), y_str
    except Exception:
        return None


def compute_threshold_metrics(
    y_true: pd.Series,
    y_proba: np.ndarray,
    pos_label: str,
    threshold: float = 0.5,
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> dict[str, Any]:
    """Compute binary classification metrics & confusion counts at a given probability threshold."""
    y_bin = (y_true.astype(str).to_numpy() == str(pos_label)).astype(int)
    y_pred = (np.asarray(y_proba, dtype=float) >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, y_pred, labels=[0, 1]).ravel()
    total = max(len(y_bin), 1)
    total_cost = float(fp * fp_cost + fn * fn_cost)

    roc_auc = float(roc_auc_score(y_bin, y_proba)) if len(np.unique(y_bin)) == 2 else float("nan")
    pr_auc = float(average_precision_score(y_bin, y_proba)) if len(np.unique(y_bin)) == 2 else float("nan")

    return {
        "threshold": round(float(threshold), 3),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": round(float(accuracy_score(y_bin, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_bin, y_pred)), 4),
        "precision": round(float(precision_score(y_bin, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_bin, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_bin, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else None,
        "positive_rate_pred": round(float(y_pred.mean()), 4),
        "positive_rate_true": round(float(y_bin.mean()), 4),
        "total_cost": round(total_cost, 2),
        "avg_cost": round(total_cost / total, 4),
    }


def find_optimal_thresholds(
    y_true: pd.Series,
    y_proba: np.ndarray,
    pos_label: str,
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Sweep thresholds (0.05..0.95) on training OOF probabilities to recommend optimal cutoffs."""
    grid = np.linspace(0.05, 0.95, 91)
    best_f1 = {"threshold": 0.5, "score": -1.0}
    best_cost = {"threshold": 0.5, "score": float("inf")}
    best_prec = {"threshold": 0.5, "score": -1.0}
    best_rec = {"threshold": 0.5, "score": -1.0}

    for thr in grid:
        m = compute_threshold_metrics(y_true, y_proba, pos_label, float(thr), fp_cost, fn_cost)
        if m["f1"] > best_f1["score"]:
            best_f1 = {"threshold": float(round(thr, 2)), "score": m["f1"]}
        if m["total_cost"] < best_cost["score"]:
            best_cost = {"threshold": float(round(thr, 2)), "score": m["total_cost"]}
        if m["recall"] >= 0.25 and m["precision"] > best_prec["score"]:
            best_prec = {"threshold": float(round(thr, 2)), "score": m["precision"]}
        if m["precision"] >= 0.25 and m["recall"] > best_rec["score"]:
            best_rec = {"threshold": float(round(thr, 2)), "score": m["recall"]}

    return {
        "f1": best_f1,
        "min_cost": best_cost,
        "precision": best_prec if best_prec["score"] >= 0 else best_f1,
        "recall": best_rec if best_rec["score"] >= 0 else best_f1,
    }


def compute_multiclass_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    yt = y_true.astype(str).to_numpy()
    yp = pd.Series(y_pred).astype(str).to_numpy()
    labels = sorted(set(classes) | set(np.unique(yt)) | set(np.unique(yp)))
    cm = confusion_matrix(yt, yp, labels=labels)
    per_class = []
    for label in labels:
        y_bin_t = (yt == label).astype(int)
        y_bin_p = (yp == label).astype(int)
        per_class.append(
            {
                "class": label,
                "support": int(y_bin_t.sum()),
                "precision": round(float(precision_score(y_bin_t, y_bin_p, zero_division=0)), 4),
                "recall": round(float(recall_score(y_bin_t, y_bin_p, zero_division=0)), 4),
                "f1": round(float(f1_score(y_bin_t, y_bin_p, zero_division=0)), 4),
            }
        )
    return {
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
        "labels": labels,
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def compute_regression_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    yt = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    residuals = yt - yp
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 0 else float("nan")
    med_ae = float(median_absolute_error(yt, yp))
    max_err = float(np.max(np.abs(residuals))) if len(residuals) else 0.0
    bias = float(np.mean(residuals)) if len(residuals) else 0.0

    nonzero = np.abs(yt) > 1e-9
    mape = float(np.mean(np.abs(residuals[nonzero] / yt[nonzero])) * 100.0) if nonzero.any() else None

    target_std = float(np.std(yt)) or 1.0
    within_half_std = float(np.mean(np.abs(residuals) <= 0.5 * target_std)) * 100.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4) if np.isfinite(r2) else None,
        "mape": round(mape, 2) if mape is not None and np.isfinite(mape) else None,
        "median_ae": round(med_ae, 4),
        "max_error": round(max_err, 4),
        "mean_bias": round(bias, 4),
        "within_half_std_pct": round(within_half_std, 1),
        "residuals": residuals,
        "y_true": yt,
        "y_pred": yp,
    }


def compute_error_slices(
    X: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    task: TaskType,
    features: list[str] | None = None,
    min_slice_size: int = 5,
    max_slices: int = 12,
    y_proba: np.ndarray | None = None,
    pos_label: str | None = None,
) -> tuple[pd.DataFrame, float]:
    """Identify feature subgroups where model error is worse than overall average.

    Returns (slices_df sorted worst-first, overall_error).
    """
    cols = [c for c in (features or list(X.columns)) if c in X.columns]
    if task == "regression":
        yt = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        row_errors = np.abs(yt - yp)
        signed_errors = yt - yp
        error_label = "MAE"
    else:
        yt = y_true.astype(str).to_numpy()
        yp = pd.Series(y_pred).astype(str).to_numpy()
        row_errors = (yt != yp).astype(float)
        signed_errors = None
        error_label = "Error rate"

    overall = float(np.mean(row_errors)) if len(row_errors) else 0.0
    rows: list[dict[str, Any]] = []

    for col in cols[:15]:
        s = X[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            valid = s.dropna()
            if valid.nunique() < 3:
                continue
            try:
                binned = pd.qcut(s, q=min(4, valid.nunique()), duplicates="drop").astype(str)
            except Exception:
                continue
            groups = binned.where(s.notna(), "Missing")
        else:
            groups = s.astype(str).where(s.notna(), "Missing")
            if groups.nunique() > 15:
                top_vals = groups.value_counts().head(10).index
                groups = groups.where(groups.isin(top_vals), "__other__")

        if groups.nunique() < 2:
            continue

        for val, idxs in groups.groupby(groups).groups.items():
            idx_arr = np.asarray(list(idxs), dtype=int)
            if len(idx_arr) < min_slice_size:
                continue
            sl_err = float(np.mean(row_errors[idx_arr]))
            ratio = (sl_err / overall) if overall > 1e-9 else (1.0 if sl_err == 0 else float("inf"))
            entry: dict[str, Any] = {
                "feature": col,
                "slice": str(val),
                "rows": int(len(idx_arr)),
                "metric": error_label,
                "slice_error": round(sl_err, 4),
                "overall_error": round(overall, 4),
                "ratio_vs_overall": round(min(ratio, 99.0), 2),
                "delta": round(sl_err - overall, 4),
            }
            if signed_errors is not None:
                entry["mean_bias"] = round(float(np.mean(signed_errors[idx_arr])), 4)
            elif task == "binary" and y_proba is not None and pos_label is not None:
                entry["avg_pred_prob"] = round(float(np.mean(y_proba[idx_arr])), 3)
                entry["true_pos_rate"] = round(float(np.mean(yt[idx_arr] == str(pos_label))), 3)
            rows.append(entry)

    if not rows:
        return pd.DataFrame(), overall

    out = pd.DataFrame(rows)
    out = out.sort_values(
        by=["ratio_vs_overall", "slice_error", "rows"],
        ascending=[False, False, False],
    ).head(max_slices).reset_index(drop=True)
    return out, overall


def build_diagnostics_insights(
    state: RunState,
    metrics: dict[str, Any],
    slices_df: pd.DataFrame,
    overall_error: float,
    recommended_threshold: float | None = None,
) -> list[str]:
    """Generate crisp plain-English diagnostic insights from computed metrics and slices."""
    insights: list[str] = []
    if state.task == "binary":
        insights.append(
            f"At threshold **{metrics['threshold']:.2f}**, precision is **{metrics['precision']:.1%}**, "
            f"recall is **{metrics['recall']:.1%}**, and F1 is **{metrics['f1']:.3f}** "
            f"({metrics['tp']} TP, {metrics['fp']} FP, {metrics['fn']} FN, {metrics['tn']} TN)."
        )
        if recommended_threshold is not None and abs(recommended_threshold - metrics["threshold"]) >= 0.05:
            insights.append(
                f"Training out-of-fold CV recommends threshold **{recommended_threshold:.2f}** "
                f"instead of {metrics['threshold']:.2f} to improve your chosen objective."
            )
        if metrics.get("pr_auc") is not None:
            insights.append(
                f"Ranking strength: ROC AUC = **{metrics.get('roc_auc')}**, "
                f"PR AUC (Average Precision) = **{metrics.get('pr_auc')}**."
            )
    elif state.task == "multiclass":
        insights.append(
            f"Overall holdout accuracy is **{metrics['accuracy']:.1%}** with "
            f"Macro F1 = **{metrics['macro_f1']:.4f}** and Weighted F1 = **{metrics['weighted_f1']:.4f}**."
        )
        per_class = metrics.get("per_class", [])
        if per_class:
            weakest = min(per_class, key=lambda c: c["f1"])
            strongest = max(per_class, key=lambda c: c["f1"])
            insights.append(
                f"Strongest class: **`{strongest['class']}`** (F1={strongest['f1']:.3f}); "
                f"weakest class: **`{weakest['class']}`** (F1={weakest['f1']:.3f}, {weakest['support']} rows)."
            )
    else:
        r2_str = f"{metrics['r2']:.3f}" if metrics.get("r2") is not None else "n/a"
        mape_str = f"{metrics['mape']:.1f}%" if metrics.get("mape") is not None else "n/a"
        insights.append(
            f"Holdout fit: MAE = **{metrics['mae']:.3f}**, RMSE = **{metrics['rmse']:.3f}**, "
            f"R² = **{r2_str}**, MAPE = **{mape_str}**."
        )
        bias = metrics["mean_bias"]
        bias_dir = "under-predicting" if bias > 0 else "over-predicting"
        insights.append(
            f"Average bias is **{bias:+.3f}** ({bias_dir} on average); "
            f"**{metrics['within_half_std_pct']:.1f}%** of errors fall within 0.5 target std dev."
        )

    if not slices_df.empty and overall_error > 0:
        worst = slices_df.iloc[0]
        if worst["ratio_vs_overall"] >= 1.25:
            insights.append(
                f"Worst error slice: **`{worst['feature']} = {worst['slice']}`** "
                f"({worst['rows']} rows) has {worst['metric']} = **{worst['slice_error']:.4f}** "
                f"(**{worst['ratio_vs_overall']:.2f}×** the overall {overall_error:.4f})."
            )
        else:
            insights.append(
                "Errors are fairly uniform across tested subgroups (no slice exceeds 1.25× overall error)."
            )
    return insights


# --- Visualization helpers ---


def make_confusion_matrix_figure(
    cm: np.ndarray,
    labels: list[str],
    title: str = "Confusion Matrix",
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=11)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    total = float(cm.sum()) or 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = val / total * 100.0
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if val > thresh else "#0f172a",
                fontsize=9,
                fontweight="bold",
            )
    fig.tight_layout()
    return fig


def make_roc_pr_curves_figure(
    y_true: pd.Series,
    y_proba: np.ndarray,
    pos_label: str,
    threshold: float = 0.5,
) -> plt.Figure:
    y_bin = (y_true.astype(str).to_numpy() == str(pos_label)).astype(int)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    if len(np.unique(y_bin)) == 2:
        fpr, tpr, roc_thr = roc_curve(y_bin, y_proba)
        auc_val = roc_auc_score(y_bin, y_proba)
        ax1.plot(fpr, tpr, color="#1d4ed8", lw=2, label=f"Model (AUC = {auc_val:.3f})")
        ax1.plot([0, 1], [0, 1], color="#94a3b8", ls="--", lw=1, label="Random")
        idx = int(np.argmin(np.abs(roc_thr - threshold)))
        ax1.scatter([fpr[idx]], [tpr[idx]], color="#dc2626", s=60, zorder=5, label=f"Thr = {threshold:.2f}")
        ax1.set_xlabel("False Positive Rate")
        ax1.set_ylabel("True Positive Rate (Recall)")
        ax1.set_title("ROC Curve", fontsize=11)
        ax1.legend(frameon=False, loc="lower right")
        ax1.grid(alpha=0.25)

        prec, rec, pr_thr = precision_recall_curve(y_bin, y_proba)
        ap_val = average_precision_score(y_bin, y_proba)
        ax2.plot(rec, prec, color="#0f766e", lw=2, label=f"Model (PR AUC = {ap_val:.3f})")
        ax2.axhline(y_bin.mean(), color="#94a3b8", ls="--", lw=1, label=f"Baseline ({y_bin.mean():.2f})")
        if len(pr_thr) > 0:
            p_idx = int(np.argmin(np.abs(pr_thr - threshold)))
            ax2.scatter([rec[p_idx]], [prec[p_idx]], color="#dc2626", s=60, zorder=5, label=f"Thr = {threshold:.2f}")
        ax2.set_xlabel("Recall")
        ax2.set_ylabel("Precision")
        ax2.set_title("Precision–Recall Curve", fontsize=11)
        ax2.legend(frameon=False, loc="lower left")
        ax2.grid(alpha=0.25)
    else:
        ax1.text(0.5, 0.5, "Single class in evaluation slice", ha="center", va="center")
        ax2.text(0.5, 0.5, "Single class in evaluation slice", ha="center", va="center")

    fig.tight_layout()
    return fig


def make_threshold_tradeoff_figure(
    y_true: pd.Series,
    y_proba: np.ndarray,
    pos_label: str,
    selected_threshold: float = 0.5,
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> plt.Figure:
    thresholds = np.linspace(0.05, 0.95, 46)
    precs, recs, f1s, costs = [], [], [], []
    for t in thresholds:
        m = compute_threshold_metrics(y_true, y_proba, pos_label, float(t), fp_cost, fn_cost)
        precs.append(m["precision"])
        recs.append(m["recall"])
        f1s.append(m["f1"])
        costs.append(m["avg_cost"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax1.plot(thresholds, precs, label="Precision", color="#2563eb", lw=2)
    ax1.plot(thresholds, recs, label="Recall", color="#16a34a", lw=2)
    ax1.plot(thresholds, f1s, label="F1", color="#9333ea", lw=2)
    ax1.axvline(selected_threshold, color="#dc2626", ls="--", lw=1.5, label=f"Selected ({selected_threshold:.2f})")
    ax1.set_xlabel("Decision threshold")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Precision / Recall / F1 vs Threshold (Training OOF)", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(thresholds, costs, color="#ea580c", lw=2, label="Avg Cost / row")
    ax2.axvline(selected_threshold, color="#dc2626", ls="--", lw=1.5, label=f"Selected ({selected_threshold:.2f})")
    ax2.set_xlabel("Decision threshold")
    ax2.set_ylabel(f"Avg Cost (FP={fp_cost:g}, FN={fn_cost:g})")
    ax2.set_title("Expected Misclassification Cost vs Threshold", fontsize=10)
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def make_regression_diagnostics_figure(reg_metrics: dict[str, Any]) -> plt.Figure:
    yt = reg_metrics["y_true"]
    yp = reg_metrics["y_pred"]
    res = reg_metrics["residuals"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))

    # 1. Actual vs Predicted
    ax = axes[0]
    ax.scatter(yt, yp, alpha=0.6, s=22, color="#1d4ed8", edgecolors="none")
    lo = float(min(np.min(yt), np.min(yp)))
    hi = float(max(np.max(yt), np.max(yp)))
    ax.plot([lo, hi], [lo, hi], color="#dc2626", ls="--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    # 2. Residuals Histogram
    ax = axes[1]
    ax.hist(res, bins=22, color="#0f766e", edgecolor="white", alpha=0.9)
    ax.axvline(0.0, color="#dc2626", ls="--", lw=1.5)
    ax.set_xlabel("Residual (Actual − Predicted)")
    ax.set_ylabel("Count")
    ax.set_title("Residuals Distribution", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)

    # 3. Residuals vs Predicted
    ax = axes[2]
    ax.scatter(yp, res, alpha=0.6, s=22, color="#4f46e5", edgecolors="none")
    ax.axhline(0.0, color="#dc2626", ls="--", lw=1.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals vs Predicted", fontsize=10.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def make_error_slices_figure(
    slices_df: pd.DataFrame,
    overall_error: float,
    error_label: str = "Error",
) -> plt.Figure | None:
    if slices_df.empty:
        return None
    top = slices_df.head(10).iloc[::-1]
    labels = [f"{r.feature}={r.slice} (n={r.rows})" for r in top.itertuples()]
    vals = top["slice_error"].to_numpy(dtype=float)
    colors = ["#dc2626" if v >= overall_error * 1.25 else "#f59e0b" if v > overall_error else "#0f766e" for v in vals]

    fig, ax = plt.subplots(figsize=(7.6, max(3.0, 0.36 * len(top) + 1.0)))
    ax.barh(labels, vals, color=colors)
    ax.axvline(overall_error, color="#1e293b", ls="--", lw=1.5, label=f"Overall {error_label} ({overall_error:.4f})")
    ax.set_xlabel(error_label)
    ax.set_title(f"Worst-Performing Subgroups ({error_label} vs Overall)", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def make_prediction_output_figure(
    scored_df: pd.DataFrame,
    state: RunState,
    top_feature: str | None = None,
) -> plt.Figure:
    """Visualize predicted target outputs (and relationship with top feature if numeric)."""
    pred_col = f"predicted_{state.target}"
    has_scatter = (
        top_feature is not None
        and top_feature in scored_df.columns
        and pd.api.types.is_numeric_dtype(scored_df[top_feature])
    )
    ncols = 2 if has_scatter else 1
    fig, axes = plt.subplots(1, ncols, figsize=(9.2 if has_scatter else 5.8, 3.6))
    ax_main = axes[0] if has_scatter else axes

    if state.task in ("binary", "multiclass"):
        vc = scored_df[pred_col].astype(str).value_counts().sort_index()
        ax_main.bar(vc.index.tolist(), vc.values.tolist(), color="#2563eb")
        ax_main.set_ylabel("Predicted Rows")
        ax_main.set_title(f"Predicted Distribution: {pred_col}", fontsize=10.5)
        ax_main.grid(axis="y", alpha=0.25)
        if has_scatter:
            ax2 = axes[1]
            prob_cols = [c for c in scored_df.columns if c.startswith("prob_")]
            if state.task == "binary" and prob_cols:
                y_plot = scored_df[prob_cols[-1]].to_numpy(dtype=float)
                ax2.scatter(scored_df[top_feature], y_plot, alpha=0.6, s=24, color="#0f766e")
                ax2.set_ylabel(prob_cols[-1])
                ax2.set_title(f"{prob_cols[-1]} vs {top_feature}", fontsize=10.5)
            else:
                ax2.hist(scored_df[top_feature].dropna(), bins=20, color="#0f766e", edgecolor="white")
                ax2.set_ylabel("Count")
                ax2.set_title(f"Scoring Distribution: {top_feature}", fontsize=10.5)
            ax2.set_xlabel(top_feature)
            ax2.grid(alpha=0.25)
    else:
        vals = pd.to_numeric(scored_df[pred_col], errors="coerce").dropna()
        ax_main.hist(vals, bins=22, color="#4f46e5", edgecolor="white")
        if len(vals):
            ax_main.axvline(float(vals.mean()), color="#dc2626", ls="--", lw=1.5, label=f"Mean={vals.mean():.2f}")
            ax_main.legend(frameon=False, fontsize=8)
        ax_main.set_xlabel(pred_col)
        ax_main.set_ylabel("Count")
        ax_main.set_title(f"Predicted Value Distribution: {pred_col}", fontsize=10.5)
        ax_main.grid(axis="y", alpha=0.25)
        if has_scatter:
            ax2 = axes[1]
            ax2.scatter(scored_df[top_feature], scored_df[pred_col], alpha=0.6, s=24, color="#0f766e")
            ax2.set_xlabel(top_feature)
            ax2.set_ylabel(pred_col)
            ax2.set_title(f"Predicted {state.target} vs {top_feature}", fontsize=10.5)
            ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig
