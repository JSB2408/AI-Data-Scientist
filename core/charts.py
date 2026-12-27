"""Interactive, theme-aware Altair charts (match Streamlit dark & light themes seamlessly)."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from core.schemas import RunState


def _theme_config(chart: alt.Chart | alt.LayerChart | alt.HConcatChart) -> Any:
    return (
        chart.configure_view(strokeOpacity=0)
        .configure_axis(gridOpacity=0.18, labelFontSize=11, titleFontSize=12)
        .configure_title(fontSize=14, anchor="start", offset=10)
        .configure_legend(labelFontSize=11, titleFontSize=11)
        .properties(background="transparent")
    )


def cv_leaderboard_chart(state: RunState) -> Any | None:
    if not state.cv_results:
        return None
    rows: list[dict[str, Any]] = []
    for r in state.cv_results:
        gap = (r.train_score - r.cv_score) if r.higher_is_better else (r.cv_score - r.train_score)
        rows.append(
            {
                "Model": r.model_name,
                "Split": "Train",
                "Score": round(r.train_score, 4),
                "Gap": round(gap, 4),
                "Std": round(r.cv_std, 4),
            }
        )
        rows.append(
            {
                "Model": r.model_name,
                "Split": "CV (validation)",
                "Score": round(r.cv_score, 4),
                "Gap": round(gap, 4),
                "Std": round(r.cv_std, 4),
            }
        )
    df = pd.DataFrame(rows)
    direction = "higher is better" if state.metric_higher_is_better else "lower is better"
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
            xOffset="Split:N",
            y=alt.Y("Score:Q", title=state.metric_name),
            color=alt.Color(
                "Split:N",
                scale=alt.Scale(domain=["Train", "CV (validation)"], range=["#60a5fa", "#14b8a6"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Model:N", "Split:N", "Score:Q", alt.Tooltip("Gap:Q", title="Train–CV Gap"), alt.Tooltip("Std:Q", title="CV Std")],
        )
        .properties(height=290, title=f"Train vs Cross-Validation {state.metric_name} ({direction})")
    )
    return _theme_config(chart)


def feature_importance_chart(state: RunState) -> Any | None:
    if not state.feature_importances:
        return None
    df = pd.DataFrame(state.feature_importances[:12]).copy()
    df["pct"] = (df["importance"] * 100.0).round(1)
    df["label"] = df["pct"].map(lambda v: f"{v:.1f}%")
    method_tag = (
        "permutation importance · training data"
        if state.feature_importance_method == "permutation_training"
        else "model-native · training data"
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None),
            x=alt.X("pct:Q", title="Relative Importance (%)"),
            color=alt.Color(
                "pct:Q",
                scale=alt.Scale(scheme="tealblues"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("pct:Q", title="Share (%)", format=".1f"),
            ],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, fontSize=11)
        .encode(
            y=alt.Y("feature:N", sort="-x"),
            x=alt.X("pct:Q"),
            text="label:N",
        )
    )
    chart = (bars + text).properties(
        height=max(260, 26 * len(df) + 50),
        title=f"Top Predicted Drivers ({method_tag})",
    )
    return _theme_config(chart)


def driver_direction_chart(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    state: RunState,
    feature_name: str,
) -> Any | None:
    """Show HOW a top feature moves the target (direction of effect, not just importance)."""
    if not feature_name or feature_name not in X_train.columns:
        return None
    s = X_train[feature_name].reset_index(drop=True)
    y = y_train.reset_index(drop=True)

    if state.task == "binary":
        pos_label = state.classes[-1] if state.classes else str(y.unique()[-1])
        y_num = (y.astype(str) == str(pos_label)).astype(float)
        y_title = f"Rate of '{pos_label}' (%)"
        scale_factor = 100.0
    elif state.task == "regression":
        y_num = pd.to_numeric(y, errors="coerce")
        y_title = f"Avg {state.target}"
        scale_factor = 1.0
    else:
        return None

    tmp = pd.DataFrame({"x": s, "y": y_num}).dropna()
    if len(tmp) < 15:
        return None

    if pd.api.types.is_numeric_dtype(tmp["x"]) and tmp["x"].nunique() >= 6:
        try:
            tmp["bucket"] = pd.qcut(tmp["x"], q=min(6, tmp["x"].nunique()), duplicates="drop")
        except Exception:
            return None
        agg = (
            tmp.groupby("bucket", observed=True)["y"]
            .agg(["mean", "count"])
            .reset_index()
        )
        agg["label"] = agg["bucket"].astype(str)
        agg["value"] = (agg["mean"] * scale_factor).round(2)
        agg["order"] = np.arange(len(agg))
        chart = (
            alt.Chart(agg)
            .mark_line(point=alt.OverlayMarkDef(size=80), strokeWidth=2.5, color="#f59e0b")
            .encode(
                x=alt.X("label:N", sort=alt.EncodingSortField(field="order"), title=feature_name, axis=alt.Axis(labelAngle=-15)),
                y=alt.Y("value:Q", title=y_title),
                tooltip=[alt.Tooltip("label:N", title="Bucket"), alt.Tooltip("value:Q", title=y_title), alt.Tooltip("count:Q", title="Rows")],
            )
            .properties(height=270, title=f"Effect Direction: How '{feature_name}' Moves '{state.target}'")
        )
        return _theme_config(chart)

    # Categorical top 8 values
    top_vals = tmp["x"].astype(str).value_counts().head(8).index
    tmp_cat = tmp[tmp["x"].astype(str).isin(top_vals)].copy()
    tmp_cat["label"] = tmp_cat["x"].astype(str)
    agg = tmp_cat.groupby("label")["y"].agg(["mean", "count"]).reset_index()
    agg["value"] = (agg["mean"] * scale_factor).round(2)
    chart = (
        alt.Chart(agg)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#f59e0b")
        .encode(
            y=alt.Y("label:N", sort="-x", title=None),
            x=alt.X("value:Q", title=y_title),
            tooltip=[alt.Tooltip("label:N", title=feature_name), alt.Tooltip("value:Q", title=y_title), alt.Tooltip("count:Q", title="Rows")],
        )
        .properties(height=270, title=f"Effect Direction: '{state.target}' by '{feature_name}'")
    )
    return _theme_config(chart)


def confusion_matrix_chart(
    cm: np.ndarray,
    labels: list[str],
    title: str = "Confusion Matrix",
) -> Any:
    total = float(cm.sum()) or 1.0
    rows = []
    for i, t_lbl in enumerate(labels):
        for j, p_lbl in enumerate(labels):
            val = int(cm[i, j])
            rows.append(
                {
                    "True": str(t_lbl),
                    "Predicted": str(p_lbl),
                    "Count": val,
                    "Pct": round(val / total * 100.0, 1),
                    "Text": f"{val} ({val / total * 100.0:.1f}%)",
                }
            )
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("True:N", sort=labels),
    )
    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["True:N", "Predicted:N", "Count:Q", alt.Tooltip("Pct:Q", title="Share (%)")],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="Text:N",
        color=alt.condition(
            alt.datum.Count > float(cm.max()) * 0.5,
            alt.value("white"),
            alt.value("#cbd5e1"),
        ),
    )
    return _theme_config((rect + text).properties(height=300, title=title))


def roc_pr_charts(
    y_true: pd.Series,
    y_proba: np.ndarray,
    pos_label: str,
    threshold: float = 0.5,
) -> tuple[Any | None, Any | None]:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    y_bin = (y_true.astype(str).to_numpy() == str(pos_label)).astype(int)
    if len(np.unique(y_bin)) < 2:
        return None, None

    fpr, tpr, roc_thr = roc_curve(y_bin, y_proba)
    auc_val = float(roc_auc_score(y_bin, y_proba))
    roc_df = pd.DataFrame({"FPR": np.round(fpr, 4), "TPR": np.round(tpr, 4)})
    r_idx = int(np.argmin(np.abs(roc_thr - threshold)))
    roc_dot = pd.DataFrame({"FPR": [float(fpr[r_idx])], "TPR": [float(tpr[r_idx])]})
    diag_df = pd.DataFrame({"FPR": [0.0, 1.0], "TPR": [0.0, 1.0]})

    roc_chart = (
        alt.Chart(roc_df).mark_line(color="#38bdf8", strokeWidth=2.5).encode(
            x=alt.X("FPR:Q", title="False Positive Rate"),
            y=alt.Y("TPR:Q", title="True Positive Rate (Recall)"),
            tooltip=["FPR:Q", "TPR:Q"],
        )
        + alt.Chart(diag_df).mark_line(color="#64748b", strokeDash=[5, 4]).encode(x="FPR:Q", y="TPR:Q")
        + alt.Chart(roc_dot).mark_point(color="#f43f5e", size=120, filled=True).encode(x="FPR:Q", y="TPR:Q")
    ).properties(height=280, title=f"ROC Curve (AUC = {auc_val:.3f})")

    prec, rec, pr_thr = precision_recall_curve(y_bin, y_proba)
    ap_val = float(average_precision_score(y_bin, y_proba))
    pr_df = pd.DataFrame({"Recall": np.round(rec, 4), "Precision": np.round(prec, 4)})
    pr_layers: Any = alt.Chart(pr_df).mark_line(color="#2dd4bf", strokeWidth=2.5).encode(
        x=alt.X("Recall:Q", title="Recall"),
        y=alt.Y("Precision:Q", title="Precision"),
        tooltip=["Recall:Q", "Precision:Q"],
    ) + alt.Chart(pd.DataFrame({"y": [float(y_bin.mean())]})).mark_rule(color="#64748b", strokeDash=[5, 4]).encode(y="y:Q")
    if len(pr_thr) > 0:
        p_idx = int(np.argmin(np.abs(pr_thr - threshold)))
        pr_dot = pd.DataFrame({"Recall": [float(rec[p_idx])], "Precision": [float(prec[p_idx])]})
        pr_layers = pr_layers + alt.Chart(pr_dot).mark_point(color="#f43f5e", size=120, filled=True).encode(x="Recall:Q", y="Precision:Q")
    pr_chart = pr_layers.properties(height=280, title=f"Precision–Recall Curve (PR AUC = {ap_val:.3f})")

    return _theme_config(roc_chart), _theme_config(pr_chart)


def threshold_tradeoff_chart(
    y_true: pd.Series,
    y_proba: np.ndarray,
    pos_label: str,
    selected_threshold: float = 0.5,
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> tuple[Any, Any]:
    from core.diagnostics import compute_threshold_metrics

    rows_m, rows_c = [], []
    for t in np.linspace(0.05, 0.95, 46):
        m = compute_threshold_metrics(y_true, y_proba, pos_label, float(t), fp_cost, fn_cost)
        for name, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")):
            rows_m.append({"Threshold": round(float(t), 2), "Metric": name, "Score": m[key]})
        rows_c.append({"Threshold": round(float(t), 2), "Avg Cost": m["avg_cost"]})

    rule = alt.Chart(pd.DataFrame({"Threshold": [round(float(selected_threshold), 2)]})).mark_rule(
        color="#f43f5e", strokeDash=[4, 4], strokeWidth=2
    ).encode(x="Threshold:Q")

    prf_chart = (
        alt.Chart(pd.DataFrame(rows_m))
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X("Threshold:Q", title="Decision Threshold"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.02])),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(domain=["Precision", "Recall", "F1"], range=["#60a5fa", "#34d399", "#c084fc"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Threshold:Q", "Metric:N", "Score:Q"],
        )
        + rule
    ).properties(height=260, title="Precision / Recall / F1 vs Threshold (Training OOF)")

    cost_chart = (
        alt.Chart(pd.DataFrame(rows_c))
        .mark_line(color="#fb923c", strokeWidth=2.5)
        .encode(
            x=alt.X("Threshold:Q", title="Decision Threshold"),
            y=alt.Y("Avg Cost:Q", title=f"Avg Cost / Row (FP={fp_cost:g}, FN={fn_cost:g})"),
            tooltip=["Threshold:Q", "Avg Cost:Q"],
        )
        + rule
    ).properties(height=260, title="Expected Cost vs Threshold (Training OOF)")

    return _theme_config(prf_chart), _theme_config(cost_chart)


def regression_diagnostics_charts(reg_metrics: dict[str, Any]) -> tuple[Any, Any, Any]:
    yt = reg_metrics["y_true"]
    yp = reg_metrics["y_pred"]
    res = reg_metrics["residuals"]
    df = pd.DataFrame({"Actual": np.round(yt, 3), "Predicted": np.round(yp, 3), "Residual": np.round(res, 3)})
    lo = float(min(np.min(yt), np.min(yp)))
    hi = float(max(np.max(yt), np.max(yp)))
    diag_line = pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})

    avp = (
        alt.Chart(df).mark_circle(opacity=0.65, size=38, color="#38bdf8").encode(
            x="Actual:Q", y="Predicted:Q", tooltip=["Actual:Q", "Predicted:Q", "Residual:Q"]
        )
        + alt.Chart(diag_line).mark_line(color="#f43f5e", strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
    ).properties(height=270, title="Actual vs Predicted")

    hist = (
        alt.Chart(df).mark_bar(color="#14b8a6", cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("Residual:Q", bin=alt.Bin(maxbins=24), title="Residual (Actual − Predicted)"),
            y=alt.Y("count()", title="Rows"),
            tooltip=[alt.Tooltip("count()", title="Rows")],
        )
        + alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#f43f5e", strokeDash=[5, 4]).encode(x="x:Q")
    ).properties(height=270, title="Residuals Distribution")

    rvp = (
        alt.Chart(df).mark_circle(opacity=0.65, size=38, color="#a78bfa").encode(
            x="Predicted:Q", y="Residual:Q", tooltip=["Actual:Q", "Predicted:Q", "Residual:Q"]
        )
        + alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#f43f5e", strokeDash=[5, 4]).encode(y="y:Q")
    ).properties(height=270, title="Residuals vs Predicted")

    return _theme_config(avp), _theme_config(hist), _theme_config(rvp)


def error_slices_chart(
    slices_df: pd.DataFrame,
    overall_error: float,
    error_label: str = "Error",
) -> Any | None:
    if slices_df.empty:
        return None
    top = slices_df.head(10).copy()
    top["Label"] = top.apply(lambda r: f"{r['feature']} = {r['slice']} (n={r['rows']})", axis=1)
    top["Severity"] = np.where(
        top["slice_error"] >= overall_error * 1.25,
        "High (≥1.25×)",
        np.where(top["slice_error"] > overall_error, "Above avg", "Better than avg"),
    )
    bars = (
        alt.Chart(top)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Label:N", sort="-x", title=None),
            x=alt.X("slice_error:Q", title=error_label),
            color=alt.Color(
                "Severity:N",
                scale=alt.Scale(
                    domain=["High (≥1.25×)", "Above avg", "Better than avg"],
                    range=["#f43f5e", "#f59e0b", "#14b8a6"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["feature:N", "slice:N", "rows:Q", "slice_error:Q", "ratio_vs_overall:Q"],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [overall_error]})).mark_rule(
        color="#e2e8f0", strokeDash=[5, 4], strokeWidth=1.8
    ).encode(x="x:Q")
    return _theme_config(
        (bars + rule).properties(
            height=max(260, 28 * len(top) + 60),
            title=f"Worst-Performing Subgroups ({error_label} vs overall {overall_error:.4f})",
        )
    )


def prediction_output_chart(
    scored_df: pd.DataFrame,
    state: RunState,
    top_feature: str | None = None,
) -> tuple[Any, Any | None]:
    pred_col = f"predicted_{state.target}"
    has_scatter = (
        top_feature is not None
        and top_feature in scored_df.columns
        and pd.api.types.is_numeric_dtype(scored_df[top_feature])
    )
    if state.task in ("binary", "multiclass"):
        vc = scored_df[pred_col].astype(str).value_counts().reset_index()
        vc.columns = ["Class", "Count"]
        dist = (
            alt.Chart(vc)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#38bdf8")
            .encode(
                x=alt.X("Class:N", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Count:Q", title="Predicted Rows"),
                tooltip=["Class:N", "Count:Q"],
            )
            .properties(height=270, title=f"Predicted Class Distribution ({pred_col})")
        )
        scatter = None
        if has_scatter:
            prob_cols = [c for c in scored_df.columns if c.startswith("prob_")]
            if state.task == "binary" and prob_cols:
                y_col = prob_cols[-1]
                scatter = (
                    alt.Chart(scored_df.head(1500))
                    .mark_circle(opacity=0.65, size=38, color="#14b8a6")
                    .encode(
                        x=alt.X(f"{top_feature}:Q"),
                        y=alt.Y(f"{y_col}:Q"),
                        tooltip=[top_feature, y_col, pred_col],
                    )
                    .properties(height=270, title=f"{y_col} vs {top_feature}")
                )
        return _theme_config(dist), (_theme_config(scatter) if scatter is not None else None)

    dist = (
        alt.Chart(scored_df.head(5000))
        .mark_bar(color="#818cf8", cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X(f"{pred_col}:Q", bin=alt.Bin(maxbins=24)),
            y=alt.Y("count()", title="Rows"),
            tooltip=[alt.Tooltip("count()", title="Rows")],
        )
        .properties(height=270, title=f"Predicted Value Distribution ({pred_col})")
    )
    scatter = None
    if has_scatter:
        scatter = (
            alt.Chart(scored_df.head(1500))
            .mark_circle(opacity=0.65, size=38, color="#14b8a6")
            .encode(
                x=alt.X(f"{top_feature}:Q"),
                y=alt.Y(f"{pred_col}:Q"),
                tooltip=[top_feature, pred_col],
            )
            .properties(height=270, title=f"Predicted {state.target} vs {top_feature}")
        )
    return _theme_config(dist), (_theme_config(scatter) if scatter is not None else None)
