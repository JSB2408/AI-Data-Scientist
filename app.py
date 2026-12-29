"""AI Data Scientist — Streamlit UI (screen only, no ML logic)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

SAMPLE_DATA_PATH = Path(__file__).resolve().parent / "data" / "churn_with_leak.csv"
SAMPLE_PROBLEM_TEXT = "Predict which customers will churn"
SAMPLE_NOTE_TEXT = (
    "Sample: which customers will leave? One column in this data secretly gives away "
    "the answer. Run it and check the Leakage Audit tab."
)

from agents.llm import LLMClient
from core.charts import (
    confusion_matrix_chart,
    cv_leaderboard_chart,
    driver_direction_chart,
    error_slices_chart,
    feature_importance_chart,
    prediction_output_chart,
    regression_diagnostics_charts,
    roc_pr_charts,
    threshold_tradeoff_chart,
)
from core.data import (
    DEFAULT_MAX_ROWS,
    MAX_UPLOAD_BYTES,
    DataValidationError,
    derive_binary_target,
    detect_date_columns,
    detect_post_outcome_columns,
    load_table,
)
from core.diagnostics import (
    build_diagnostics_insights,
    compute_binary_oof_proba,
    compute_error_slices,
    compute_multiclass_metrics,
    compute_regression_metrics,
    compute_threshold_metrics,
    find_optimal_thresholds,
    get_binary_classes_and_proba,
)
from core.export import (
    export_markdown_report,
    generate_training_script,
    serialize_model_joblib,
)
from core.predict import predict_dataframe
from core.schemas import RunState, UserOverrides
from orchestrator import Orchestrator, RunArtifact

load_dotenv(override=False)

st.set_page_config(
    page_title="AI Data Scientist",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="auto",
)


def _inject_theme() -> None:
    """Apply subtle, minimal dark-UI polish and calm entrance/hover animations."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulseDot {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(0.88); }
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        /* Clean, breathable page container (clears Streamlit fixed top bar) */
        .block-container {
            max-width: 1180px;
            padding-top: 4.5rem !important;
            padding-bottom: 3rem;
            animation: fadeInUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        }

        /* Subtle hero title & divider */
        h1 {
            font-weight: 700 !important;
            letter-spacing: -0.03em !important;
            font-size: 2.2rem !important;
            margin-bottom: 0.15rem !important;
        }
        h2, h3 {
            font-weight: 600 !important;
            letter-spacing: -0.015em !important;
        }
        .app-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 12px;
            border-radius: 999px;
            background: rgba(20, 184, 166, 0.10);
            border: 1px solid rgba(45, 212, 191, 0.28);
            color: #5eead4;
            font-size: 0.74rem;
            font-weight: 500;
            line-height: 1.25;
            letter-spacing: 0.02em;
            margin-top: 0.35rem;
            margin-bottom: 0.65rem;
            animation: fadeInUp 0.35s ease both;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #2dd4bf;
            display: inline-block;
            animation: pulseDot 2.4s ease-in-out infinite;
        }
        .status-dot.muted {
            background: #94a3b8;
        }
        .sidebar-status {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 9px 12px;
            border-radius: 10px;
            background: rgba(148, 163, 184, 0.07);
            border: 1px solid rgba(148, 163, 184, 0.14);
            font-size: 0.84rem;
            color: #e2e8f0;
            margin-bottom: 1rem;
        }

        /* Minimal 3-step empty-state guide */
        .step-strip {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-top: 1.25rem;
            animation: fadeInUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .step-card {
            padding: 14px 16px;
            border-radius: 12px;
            background: rgba(17, 24, 39, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.12);
            transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease;
        }
        .step-card:hover {
            transform: translateY(-2px);
            border-color: rgba(45, 212, 191, 0.35);
            background: rgba(17, 24, 39, 0.8);
        }
        .step-num {
            font-size: 0.72rem;
            font-weight: 600;
            color: #2dd4bf;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 4px;
        }
        .step-title {
            font-size: 0.94rem;
            font-weight: 600;
            color: #f1f5f9;
            margin-bottom: 3px;
        }
        .step-desc {
            font-size: 0.81rem;
            color: #94a3b8;
            line-height: 1.45;
        }
        @media (max-width: 720px) {
            .step-strip { grid-template-columns: 1fr; }
        }

        /* Metric cards & bordered containers */
        div[data-testid="stMetric"] {
            padding: 14px 16px;
            border-radius: 12px;
            background: rgba(17, 24, 39, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.13);
            transition: transform 0.2s ease, border-color 0.2s ease;
            animation: fadeInUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(45, 212, 191, 0.32);
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.82rem !important;
            color: #94a3b8 !important;
        }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {
            font-size: 1.48rem !important;
            line-height: 1.28 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: break-word !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px !important;
            border-color: rgba(148, 163, 184, 0.13) !important;
            background: rgba(17, 24, 39, 0.42);
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(45, 212, 191, 0.28) !important;
        }

        /* File uploader dropzone */
        section[data-testid="stFileUploaderDropzone"] {
            border-radius: 14px;
            border: 1.5px dashed rgba(148, 163, 184, 0.28);
            background: rgba(17, 24, 39, 0.45);
            padding: 1.35rem 1.25rem;
            transition: border-color 0.22s ease, background 0.22s ease;
        }
        section[data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(45, 212, 191, 0.65);
            background: rgba(20, 184, 166, 0.05);
        }

        /* Buttons — refined transitions, subtle hover lift */
        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
            border-radius: 10px !important;
            font-weight: 500 !important;
            transition: transform 0.16s ease, box-shadow 0.2s ease, border-color 0.2s ease, background-color 0.2s ease !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
        }
        .stButton > button:active, .stDownloadButton > button:active, .stFormSubmitButton > button:active {
            transform: scale(0.985);
        }
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%) !important;
            color: #042f2e !important;
            border: none !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.2rem !important;
        }
        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
            box-shadow: 0 8px 24px rgba(20, 184, 166, 0.28) !important;
        }

        /* Minimal clean tabs with smooth fade */
        div[data-testid="stTabs"] button[role="tab"] {
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            padding: 0.5rem 0.2rem !important;
            transition: color 0.18s ease !important;
        }
        div[data-testid="stTabs"] div[role="tabpanel"] {
            animation: fadeInUp 0.32s cubic-bezier(0.22, 1, 0.36, 1) both;
            padding-top: 0.65rem;
        }

        /* Subtle expanders & alerts */
        details[data-testid="stExpander"] {
            border-radius: 12px !important;
            border-color: rgba(148, 163, 184, 0.14) !important;
            background: rgba(17, 24, 39, 0.35);
            transition: border-color 0.2s ease;
        }
        details[data-testid="stExpander"]:hover {
            border-color: rgba(148, 163, 184, 0.28) !important;
        }
        div[data-testid="stAlert"] {
            border-radius: 10px !important;
            border: 1px solid rgba(148, 163, 184, 0.14) !important;
            animation: fadeInUp 0.3s ease both;
        }

        /* Respect accessibility motion preferences */
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_load_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    return load_table(file_bytes, filename=filename, max_upload_bytes=MAX_UPLOAD_BYTES)


def _llm_status_label() -> tuple[bool, str]:
    client = LLMClient()
    if client.available:
        return True, f"LLM active (`{client.model}`)"
    return False, "Rule-based fallback mode (no API key needed)"


def _show_chart(chart) -> None:
    if chart is not None:
        st.altair_chart(chart, width="stretch")


def _render_decision_log(state: RunState) -> None:
    if not state.decision_log:
        st.caption("Waiting for agents to start...")
        return
    rows = [
        {
            "Time": e.time,
            "Agent": e.agent,
            "Decision": e.decision,
            "Reason": e.reason,
        }
        for e in state.decision_log
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _get_cached_oof(artifact: RunArtifact):
    """Compute binary training OOF probabilities once per run for leakage-free threshold tuning."""
    state = artifact.state
    run_key = f"{state.dataset_name}|{state.target}|{state.best_model}|{state.train_rows}|{len(state.features)}|{state.random_state}"
    if st.session_state.get("_oof_key") != run_key:
        st.session_state["_oof_key"] = run_key
        st.session_state["_oof_result"] = compute_binary_oof_proba(
            artifact.pipeline,
            artifact.X_train[state.features],
            artifact.y_train,
            split_strategy=state.split_strategy,
            random_state=state.random_state,
        )
    return st.session_state.get("_oof_result")


def _top_raw_feature(state: RunState) -> str | None:
    for item in state.feature_importances:
        name = str(item.get("feature", ""))
        if name in state.features:
            return name
        for feat in state.features:
            if name.startswith(f"{feat}_") or name.startswith(f"{feat}__"):
                return feat
    return state.features[0] if state.features else None


def _render_insight_cards(state: RunState) -> None:
    cards = list(state.insight_cards)
    if state.feature_importances:
        top = state.feature_importances[0]
        share = float(top["importance"]) * 100.0
        cards.insert(
            0,
            {
                "title": f"Top Driver: {top['feature']} ({share:.1f}%)",
                "severity": "warn" if share >= 45.0 else "ok",
                "body": (
                    f"'{top['feature']}' drives **{share:.1f}%** of model importance"
                    + (
                        " — double-check that it isn't a proxy or formula for the target!"
                        if share >= 45.0
                        else " across training data."
                    )
                ),
            },
        )
    if state.dropped:
        dropped_preview = ", ".join(f"`{k}`" for k in list(state.dropped.keys())[:5])
        more = f" (+{len(state.dropped) - 5} more)" if len(state.dropped) > 5 else ""
        cards.append(
            {
                "title": f"Columns Automatically Removed ({len(state.dropped)})",
                "severity": "info",
                "body": f"Dropped: {dropped_preview}{more}. See **Leakage Audit** or **Dropped & Model Card** for exact reasons.",
            }
        )

    if not cards:
        return

    icon_map = {"high": "🚨", "warn": "⚠️", "ok": "✅", "info": "📊"}
    cols_per_row = 3
    for i in range(0, len(cards), cols_per_row):
        row_cards = cards[i : i + cols_per_row]
        grid = st.columns(len(row_cards))
        for col_ui, card in zip(grid, row_cards):
            with col_ui:
                with st.container(border=True):
                    icon = icon_map.get(card.get("severity", "info"), "📊")
                    st.markdown(f"**{icon} {card['title']}**")
                    st.caption(card["body"])


def _render_diagnostics_tab(artifact: RunArtifact) -> float:
    """Render post-selection diagnostics, threshold tuning, and worst-slice error analysis."""
    state = artifact.state
    X_test_f = artifact.X_test[state.features]
    y_test = artifact.y_test
    active_threshold = 0.5

    st.subheader("Post-Selection Diagnostics & Error Analysis")
    st.caption(
        "Read-only holdout inspection after model selection. Binary threshold recommendations "
        "are computed strictly from training out-of-fold cross-validation — never from the test set."
    )

    if state.task == "binary":
        classes, pos_label, test_proba = get_binary_classes_and_proba(artifact.pipeline, X_test_f)
        oof = _get_cached_oof(artifact)

        st.markdown("#### Decision Threshold & Business Cost Tuning")
        tc1, tc2, tc3 = st.columns([2, 1, 1])
        with tc1:
            objective = st.selectbox(
                "Optimize threshold for (using training OOF CV)",
                options=["F1 score", "Minimum cost", "Precision (recall ≥ 25%)", "Recall (precision ≥ 25%)"],
            )
        with tc2:
            fp_cost = st.number_input("False Positive cost", min_value=0.1, max_value=1000.0, value=1.0, step=0.5)
        with tc3:
            fn_cost = st.number_input("False Negative cost", min_value=0.1, max_value=1000.0, value=1.0, step=0.5)

        recommended_thr = 0.5
        if oof is not None:
            _, oof_pos_label, oof_proba, oof_y = oof
            recs = find_optimal_thresholds(oof_y, oof_proba, oof_pos_label, fp_cost=fp_cost, fn_cost=fn_cost)
            obj_key = {
                "F1 score": "f1",
                "Minimum cost": "min_cost",
                "Precision (recall ≥ 25%)": "precision",
                "Recall (precision ≥ 25%)": "recall",
            }[objective]
            recommended_thr = recs[obj_key]["threshold"]
            st.caption(
                f"Training OOF recommendation — **F1:** `{recs['f1']['threshold']:.2f}` "
                f"| **Min cost:** `{recs['min_cost']['threshold']:.2f}` "
                f"| **Precision:** `{recs['precision']['threshold']:.2f}` "
                f"| **Recall:** `{recs['recall']['threshold']:.2f}`"
            )

        active_threshold = st.slider(
            f"Decision threshold for positive class '{pos_label}' (also applied in Predict tab)",
            min_value=0.05,
            max_value=0.95,
            value=float(recommended_thr),
            step=0.01,
        )

        metrics = compute_threshold_metrics(
            y_test, test_proba, pos_label, threshold=active_threshold, fp_cost=fp_cost, fn_cost=fn_cost
        )
        neg_label = classes[0] if len(classes) > 1 else f"not_{pos_label}"
        test_preds = pd.Series(
            [pos_label if p >= active_threshold else neg_label for p in test_proba]
        ).to_numpy()

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Precision", f"{metrics['precision']:.3f}")
        m2.metric("Recall", f"{metrics['recall']:.3f}")
        m3.metric("F1 Score", f"{metrics['f1']:.3f}")
        m4.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        m5.metric("PR AUC", f"{metrics['pr_auc']:.3f}" if metrics["pr_auc"] is not None else "—")
        m6.metric("Total Cost", f"{metrics['total_cost']:g}")

        cm_arr = np.asarray([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
        c_cm, c_roc, c_pr = st.columns(3)
        with c_cm:
            _show_chart(
                confusion_matrix_chart(
                    cm_arr, labels=[neg_label, pos_label], title=f"Confusion Matrix (thr = {active_threshold:.2f})"
                )
            )
        roc_c, pr_c = roc_pr_charts(y_test, test_proba, pos_label, threshold=active_threshold)
        with c_roc:
            _show_chart(roc_c)
        with c_pr:
            _show_chart(pr_c)

        if oof is not None:
            _, oof_pos_label, oof_proba, oof_y = oof
            prf_c, cost_c = threshold_tradeoff_chart(
                oof_y, oof_proba, oof_pos_label,
                selected_threshold=active_threshold,
                fp_cost=fp_cost,
                fn_cost=fn_cost,
            )
            t1, t2 = st.columns(2)
            with t1:
                _show_chart(prf_c)
            with t2:
                _show_chart(cost_c)

        slices_df, overall_err = compute_error_slices(
            X_test_f, y_test, test_preds, task="binary",
            features=state.features, y_proba=test_proba, pos_label=pos_label,
        )
        diag_insights = build_diagnostics_insights(
            state, metrics, slices_df, overall_err, recommended_threshold=recommended_thr
        )

    elif state.task == "multiclass":
        test_preds = artifact.pipeline.predict(X_test_f)
        metrics = compute_multiclass_metrics(y_test, test_preds, state.classes)

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        m2.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        m3.metric("Weighted F1", f"{metrics['weighted_f1']:.3f}")

        left, right = st.columns(2)
        with left:
            _show_chart(
                confusion_matrix_chart(
                    metrics["confusion_matrix"],
                    labels=metrics["labels"],
                    title="Multiclass Confusion Matrix (Holdout Test)",
                )
            )
        with right:
            st.markdown("#### Per-Class Performance")
            st.dataframe(pd.DataFrame(metrics["per_class"]), width="stretch", hide_index=True)

        slices_df, overall_err = compute_error_slices(
            X_test_f, y_test, test_preds, task="multiclass", features=state.features
        )
        diag_insights = build_diagnostics_insights(state, metrics, slices_df, overall_err)

    else:
        test_preds = artifact.pipeline.predict(X_test_f)
        metrics = compute_regression_metrics(y_test, test_preds)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("MAE", f"{metrics['mae']:.3f}")
        m2.metric("RMSE", f"{metrics['rmse']:.3f}")
        m3.metric("R²", f"{metrics['r2']:.3f}" if metrics["r2"] is not None else "—")
        m4.metric("MAPE", f"{metrics['mape']:.1f}%" if metrics["mape"] is not None else "—")
        m5.metric("Median AE", f"{metrics['median_ae']:.3f}")
        m6.metric("Mean Bias", f"{metrics['mean_bias']:+.3f}")

        avp_c, hist_c, rvp_c = regression_diagnostics_charts(metrics)
        r1, r2, r3 = st.columns(3)
        with r1:
            _show_chart(avp_c)
        with r2:
            _show_chart(hist_c)
        with r3:
            _show_chart(rvp_c)

        slices_df, overall_err = compute_error_slices(
            X_test_f, y_test, test_preds, task="regression", features=state.features
        )
        diag_insights = build_diagnostics_insights(state, metrics, slices_df, overall_err)

    if diag_insights:
        st.markdown("#### Diagnostic Insights")
        cols = st.columns(min(len(diag_insights), 3))
        for idx, line in enumerate(diag_insights):
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    st.markdown(line)

    st.markdown("#### Worst-Slice Error Analysis")
    if slices_df.empty:
        st.caption("Not enough rows per subgroup on the holdout split to compute slice comparisons.")
    else:
        err_label = "MAE" if state.task == "regression" else "Error rate"
        _show_chart(error_slices_chart(slices_df, overall_err, error_label=err_label))
        with st.expander("Subgroup Error Table", expanded=False):
            st.dataframe(slices_df, width="stretch", hide_index=True)

    return active_threshold


def _render_predict_tab(artifact: RunArtifact, active_threshold: float) -> None:
    state = artifact.state
    schema = state.input_schema
    features = list(schema.get("features", state.features))
    col_specs = schema.get("columns", {})

    st.subheader("Predict on New Data")
    if state.task == "binary":
        st.caption(
            f"Using decision threshold **`{active_threshold:.2f}`** "
            "(adjust it anytime in the **Diagnostics & Error Analysis** tab)."
        )
    else:
        st.caption("Validate incoming features against the training schema and score new rows instantly.")

    sub_batch, sub_single = st.tabs(["Batch Upload (CSV / Excel)", "Single-Row Prediction Form"])

    with sub_batch:
        scoring_file = st.file_uploader(
            "Upload new rows to predict (CSV or Excel)",
            type=["csv", "xlsx", "xls"],
            key="scoring_uploader",
        )
        st.caption(f"Required columns ({len(features)}): " + ", ".join(f"`{c}`" for c in features))

        if scoring_file is not None:
            try:
                df_new = _cached_load_table(scoring_file.getvalue(), scoring_file.name)
                scored_df, summary, warnings, _ = predict_dataframe(
                    artifact.pipeline,
                    df_new,
                    state=state,
                    schema=schema,
                    threshold=active_threshold,
                )
            except DataValidationError as exc:
                st.error(str(exc))
            except Exception:
                st.error(
                    "Could not generate predictions for the uploaded file. "
                    "Please check that column types match the training dataset."
                )
            else:
                st.success(f"Scored **{summary['rows_scored']:,}** rows from `{scoring_file.name}`.")
                for w in warnings:
                    st.warning(w)

                if state.task in ("binary", "multiclass"):
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Rows Scored", f"{summary['rows_scored']:,}")
                    k2.metric(
                        "Avg Confidence",
                        f"{summary['avg_confidence']:.1%}" if summary.get("avg_confidence") is not None else "—",
                    )
                    k3.metric("Low-Confidence Rows", f"{summary.get('low_confidence_rows', 0):,}")
                    st.caption(
                        "Predicted class counts: "
                        + ", ".join(f"**{k}**: {v:,}" for k, v in summary["predicted_counts"].items())
                    )
                else:
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Rows Scored", f"{summary['rows_scored']:,}")
                    k2.metric("Mean Prediction", f"{summary['mean']:.3f}")
                    k3.metric("Median Prediction", f"{summary['median']:.3f}")
                    k4.metric("Range", f"{summary['min']:.2f} → {summary['max']:.2f}")

                dist_c, scat_c = prediction_output_chart(
                    scored_df, state=state, top_feature=_top_raw_feature(state)
                )
                if scat_c is not None:
                    p1, p2 = st.columns(2)
                    with p1:
                        _show_chart(dist_c)
                    with p2:
                        _show_chart(scat_c)
                else:
                    _show_chart(dist_c)

                st.dataframe(scored_df.head(50), width="stretch", hide_index=True)

                csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Predictions (.csv)",
                    data=csv_bytes,
                    file_name=f"predictions_{state.target}.csv",
                    mime="text/csv",
                    width="stretch",
                )

    with sub_single:
        with st.form("single_row_predict_form"):
            inputs: dict[str, object] = {}
            grid_cols = st.columns(2)
            for idx, feat in enumerate(features):
                spec = col_specs.get(feat, {})
                role = spec.get("role", "categorical")
                with grid_cols[idx % 2]:
                    if role == "numeric":
                        default_val = float(spec.get("default", 0.0))
                        inputs[feat] = st.number_input(
                            f"{feat}",
                            value=default_val,
                            help=f"Training range: [{spec.get('min')}, {spec.get('max')}]",
                            key=f"sr_{feat}",
                        )
                    elif role == "numeric_text":
                        inputs[feat] = st.text_input(
                            f"{feat} (numeric text)",
                            value=str(spec.get("default", "0")),
                            help=f"Training numeric range: [{spec.get('min')}, {spec.get('max')}]",
                            key=f"sr_{feat}",
                        )
                    elif role == "date":
                        inputs[feat] = st.text_input(
                            f"{feat} (YYYY-MM-DD)",
                            value=str(spec.get("default", "2025-01-01")),
                            help=f"Training dates: {spec.get('min')} to {spec.get('max')}",
                            key=f"sr_{feat}",
                        )
                    else:
                        cats = list(spec.get("categories", ["missing"])) or ["missing"]
                        inputs[feat] = st.selectbox(f"{feat}", options=cats, index=0, key=f"sr_{feat}")
            submitted = st.form_submit_button("Predict Single Row", type="primary", width="stretch")

        if submitted:
            try:
                single_df = pd.DataFrame([inputs])
                scored_one, _, warn_one, _ = predict_dataframe(
                    artifact.pipeline, single_df, state=state, schema=schema, threshold=active_threshold
                )
            except Exception:
                st.error("Unable to score this row. Please check the entered values.")
            else:
                for w in warn_one:
                    st.warning(w)
                row = scored_one.iloc[0]
                pred_val = row[f"predicted_{state.target}"]
                if state.task in ("binary", "multiclass"):
                    conf = row["confidence"] if "confidence" in row else None
                    st.success(
                        f"**Predicted `{state.target}`:** **`{pred_val}`**"
                        + (f"  ·  **Confidence:** {float(conf):.1%}" if conf is not None else "")
                    )
                    prob_cols = [c for c in scored_one.columns if c.startswith("prob_")]
                    if prob_cols:
                        prob_df = pd.DataFrame(
                            {
                                "Class": [c.replace("prob_", "") for c in prob_cols],
                                "Probability": [float(row[c]) for c in prob_cols],
                            }
                        ).set_index("Class")
                        st.bar_chart(prob_df, width="stretch")
                else:
                    st.success(f"**Predicted `{state.target}`:** **`{float(pred_val):,.4f}`**")


def _render_results(artifact: RunArtifact) -> None:
    state = artifact.state

    st.divider()
    st.header("Results")

    # Key metrics banner (give Winning Model extra width so names never truncate)
    c1, c2, c3, c4 = st.columns([1.0, 0.9, 1.45, 0.85])
    delta_str = None
    delta_color = "normal"
    if state.test_score is not None and state.baseline_test_score is not None:
        raw_delta = state.test_score - state.baseline_test_score
        delta_str = f"{raw_delta:+.4f} vs baseline"
        delta_color = "normal" if state.metric_higher_is_better else "inverse"

    c1.metric(
        f"Holdout Test {state.metric_name}",
        f"{state.test_score:.4f}" if state.test_score is not None else "—",
        delta=delta_str,
        delta_color=delta_color,
    )
    c2.metric(
        f"Baseline {state.metric_name}",
        f"{state.baseline_test_score:.4f}" if state.baseline_test_score is not None else "—",
    )
    pretty_model = str(state.best_model).replace("_", " ").title() if state.best_model else "—"
    c3.metric("Winning Model", pretty_model)
    c4.metric(
        "Features Kept / Dropped",
        f"{len(state.features)} / {len(state.dropped)}",
    )

    if state.warnings:
        with st.expander(f"Run notices ({len(state.warnings)})", expanded=False):
            for w in state.warnings:
                st.warning(w)

    high_audit = sum(1 for f in state.audit_findings if f.severity == "high")
    audit_label = f"Leakage Audit ({len(state.audit_findings)})" + (" 🚨" if high_audit else "")
    tabs = st.tabs(
        [
            "Summary & Insights",
            "Diagnostics & Error Analysis",
            "Predict on New Data",
            audit_label,
            "Decision Log",
            "Dropped & Model Card",
            "Downloads",
        ]
    )

    # Tab 1: Summary & Insights (Interactive Dark-Theme Charts + Insight Cards)
    with tabs[0]:
        st.subheader("Executive Summary")
        st.markdown(state.summary)

        st.subheader("Key Insight Cards")
        _render_insight_cards(state)

        col_a, col_b = st.columns(2)
        with col_a:
            _show_chart(cv_leaderboard_chart(state))
        with col_b:
            _show_chart(feature_importance_chart(state))

        # Direction-of-effect chart: shows HOW top driver moves the target
        top_feat = _top_raw_feature(state)
        if top_feat and state.task in ("binary", "regression"):
            dir_chart = driver_direction_chart(artifact.X_train, artifact.y_train, state, top_feat)
            if dir_chart is not None:
                _show_chart(dir_chart)

        if state.recommendations:
            st.subheader("Recommended Next Steps")
            for rec in state.recommendations:
                st.markdown(f"- {rec}")

        if state.cv_results:
            st.subheader("Cross-Validation Leaderboard (Training Data Only)")
            cv_df = pd.DataFrame(
                [
                    {
                        "Model": r.model_name,
                        f"CV {state.metric_name}": r.cv_score,
                        "CV Std": r.cv_std,
                        f"Train {state.metric_name}": r.train_score,
                        "Train–CV Gap": round(
                            (r.train_score - r.cv_score) if r.higher_is_better else (r.cv_score - r.train_score),
                            4,
                        ),
                        "Tuned": "Yes" if r.is_tuned else "No",
                        "Seconds": r.fit_seconds,
                    }
                    for r in state.cv_results
                ]
            )
            st.dataframe(cv_df, width="stretch", hide_index=True)

    # Tab 2: Diagnostics & Error Analysis
    with tabs[1]:
        active_threshold = _render_diagnostics_tab(artifact)

    # Tab 3: Predict on New Data
    with tabs[2]:
        _render_predict_tab(artifact, active_threshold=active_threshold)

    # Tab 4: Leakage Audit
    with tabs[3]:
        st.subheader("Leakage & Overfitting Audit")
        st.caption(
            "All checks run strictly on training data (cross-validation). Includes dropped IDs, "
            "constants, post-outcome column warnings, mixed-currency warnings, 2-column composite "
            "leaks, and overfitting gaps across every model."
        )
        if not state.audit_findings:
            st.success("No leakage or overfitting issues were flagged.")
        else:
            for f in state.audit_findings:
                badge = {"high": "🚨 HIGH", "medium": "⚠️ MEDIUM", "info": "ℹ️ INFO"}[f.severity]
                col_label = f"`{f.column}`" if f.column else "Dataset / Model"
                with st.container(border=True):
                    st.markdown(f"**{badge} — {f.check}** ({col_label}) · Action: **{f.action_label}**")
                    st.markdown(f"- **Evidence:** {f.evidence}")
                    st.markdown(f"- **How to override:** {f.override_hint}")

    # Tab 5: Decision Log
    with tabs[4]:
        st.subheader("Agent Decision Log")
        _render_decision_log(state)

    # Tab 6: Dropped Columns & Model Card
    with tabs[5]:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Dropped Columns")
            if state.dropped:
                dropped_df = pd.DataFrame(
                    [{"Column": k, "Reason": v} for k, v in state.dropped.items()]
                )
                st.dataframe(dropped_df, width="stretch", hide_index=True)
            else:
                st.caption("No columns were dropped.")
        with c_right:
            st.subheader("Model Card")
            card_df = pd.DataFrame(
                [{"Field": k, "Value": str(v)} for k, v in state.model_card.items()]
            )
            st.dataframe(card_df, width="stretch", hide_index=True)

    # Tab 7: Downloads
    with tabs[6]:
        st.subheader("Export Reproducible Artifacts")
        model_bytes = serialize_model_joblib(artifact.pipeline)
        report_md = export_markdown_report(state)
        script_py = generate_training_script(
            state, artifact.X_train, default_data_path=state.dataset_name
        )

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "Download Trained Model (.joblib)",
                data=model_bytes,
                file_name="model.joblib",
                mime="application/octet-stream",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download Report (.md)",
                data=report_md,
                file_name="run_report.md",
                mime="text/markdown",
                width="stretch",
            )
        with d3:
            st.download_button(
                "Download Training Script (.py)",
                data=script_py,
                file_name="train_model.py",
                mime="text/x-python",
                width="stretch",
            )
        with st.expander("Preview Standalone Training Script", expanded=False):
            st.code(script_py, language="python")


def main() -> None:
    _inject_theme()

    llm_ok, llm_label = _llm_status_label()
    st.markdown(
        '<div class="app-pill"><span class="status-dot"></span>7-Agent Tabular ML · Leak-Free Pipeline</div>',
        unsafe_allow_html=True,
    )
    st.title("AI Data Scientist")
    st.caption(
        "Upload a spreadsheet and describe your goal — get cleaned features, leakage checks, "
        "interactive diagnostics, live predictions, and reproducible code."
    )

    with st.sidebar:
        st.subheader("Run Settings")
        dot_cls = "status-dot" if llm_ok else "status-dot muted"
        clean_label = llm_label.replace("`", "")
        st.markdown(
            f'<div class="sidebar-status"><span class="{dot_cls}"></span><span>{clean_label}</span></div>',
            unsafe_allow_html=True,
        )
        max_rows = st.number_input(
            "Max rows to sample (speed cap)",
            min_value=100,
            max_value=200_000,
            value=DEFAULT_MAX_ROWS,
            step=1000,
        )
        test_pct = st.slider("Holdout test set (%)", min_value=10, max_value=40, value=20, step=5)
        random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
        st.divider()
        st.caption(
            "Safeguards: holdout split before fitting · summaries only to LLM · zero LLM code execution."
        )

    uploaded = st.file_uploader(
        f"Upload dataset (CSV or Excel, max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        type=["csv", "xlsx", "xls"],
    )

    using_sample = False
    if uploaded is not None:
        # User uploaded their own file: prefer it and clear sample mode + sample problem text
        if st.session_state.get("use_sample_data"):
            st.session_state["use_sample_data"] = False
            st.session_state["problem_text"] = ""
        file_bytes = uploaded.getvalue()
        dataset_name = uploaded.name
    else:
        if not st.session_state.get("use_sample_data"):
            if st.button("No dataset? Try with sample data"):
                st.session_state["use_sample_data"] = True
                st.session_state["problem_text"] = SAMPLE_PROBLEM_TEXT
                st.rerun()

        if not st.session_state.get("use_sample_data"):
            st.markdown(
                """
                <div class="step-strip">
                    <div class="step-card">
                        <div class="step-num">Step 01</div>
                        <div class="step-title">Upload your table</div>
                        <div class="step-desc">Drop any CSV or Excel file (up to 25 MB), or load the sample churn dataset above.</div>
                    </div>
                    <div class="step-card">
                        <div class="step-num">Step 02</div>
                        <div class="step-title">Describe the goal</div>
                        <div class="step-desc">Write what you want to predict in plain English — or build a derived yes/no target.</div>
                    </div>
                    <div class="step-card">
                        <div class="step-num">Step 03</div>
                        <div class="step-title">Audit, score &amp; export</div>
                        <div class="step-desc">Inspect leakage checks, tune thresholds, score new rows, and download reproducing code.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        try:
            file_bytes = SAMPLE_DATA_PATH.read_bytes()
        except OSError:
            st.session_state["use_sample_data"] = False
            st.error("Sample dataset `data/churn_with_leak.csv` could not be found.")
            return
        dataset_name = SAMPLE_DATA_PATH.name
        using_sample = True

    file_sig = hashlib.sha256(file_bytes).hexdigest()[:16]

    try:
        df = _cached_load_table(file_bytes, dataset_name)
    except DataValidationError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to read the uploaded file. Please confirm it is a valid CSV or Excel spreadsheet.")
        return

    if st.session_state.get("last_file_sig") != file_sig:
        st.session_state["last_file_sig"] = file_sig
        st.session_state.pop("run_artifact", None)
        st.session_state.pop("_oof_key", None)
        st.session_state.pop("_oof_result", None)
        st.session_state["override_keep"] = []
        st.session_state["override_drop"] = []

    if using_sample:
        msg_col, clear_col = st.columns([5, 1.1])
        with msg_col:
            st.success(f"Loaded **{dataset_name}** — {len(df):,} rows × {len(df.columns)} columns.")
        with clear_col:
            if st.button("Clear sample", width="stretch"):
                st.session_state["use_sample_data"] = False
                st.session_state["problem_text"] = ""
                st.session_state.pop("run_artifact", None)
                st.session_state.pop("last_file_sig", None)
                st.rerun()
        st.info(SAMPLE_NOTE_TEXT)
    else:
        st.success(f"Loaded **{dataset_name}** — {len(df):,} rows × {len(df.columns)} columns.")
    if len(df) > int(max_rows):
        st.info(
            f"This file has {len(df):,} rows; {int(max_rows):,} rows will be deterministically sampled for training."
        )

    with st.expander("Data Preview (first 20 rows)", expanded=False):
        st.dataframe(df.head(20), width="stretch")

    st.subheader("Configure Run")
    st.session_state.setdefault("problem_text", "")
    problem = st.text_area(
        "Describe your problem",
        placeholder="e.g., Predict whether a restaurant will get rated (Aggregate rating > 0) or score >= 3.5.",
        height=90,
        key="problem_text",
    )

    # Optional: Derive a binary threshold target (e.g., Aggregate rating > 0, or >= 3.5 given > 0)
    work_df = df
    derived_target_name: str | None = None
    with st.expander("Build Derived Binary Target (optional — e.g. 'rating > 0' or 'rating >= 3.5')", expanded=False):
        use_derived = st.checkbox("Create a binary target from a numeric column", value=False)
        if use_derived:
            num_cols = list(df.select_dtypes(include=[np.number]).columns)
            if not num_cols:
                st.warning("No numeric columns available to derive a threshold target.")
            else:
                d1, d2, d3, d4 = st.columns([2, 1, 1, 2])
                with d1:
                    src_col = st.selectbox("Source numeric column", options=num_cols, key="drv_src")
                with d2:
                    drv_op = st.selectbox("Operator", options=[">", ">=", "<", "<="], key="drv_op")
                with d3:
                    drv_thr = st.number_input("Threshold", value=0.0, step=0.5, key="drv_thr")
                with d4:
                    derived_target_name = st.text_input("New target name", value="target_flag", key="drv_name").strip() or "target_flag"
                only_pos = st.checkbox(
                    f"Filter to rows where `{src_col} > 0` first (Stage 2 conditional model)",
                    value=False,
                    key="drv_filter",
                )
                try:
                    work_df = derive_binary_target(
                        df,
                        source_col=src_col,
                        operator=drv_op,
                        threshold=float(drv_thr),
                        new_target_name=derived_target_name,
                        filter_col=src_col if only_pos else None,
                        filter_gt=0.0 if only_pos else None,
                        drop_source_cols=[src_col],
                    )
                    pos_rate = float(work_df[derived_target_name].mean()) * 100.0
                    st.caption(
                        f"Derived `{derived_target_name}` = (`{src_col} {drv_op} {drv_thr}`) → "
                        f"**{len(work_df):,} rows**, **{pos_rate:.1f}% positive** (dropped `{src_col}` to prevent leakage)."
                    )
                except DataValidationError as exc:
                    st.error(str(exc))
                    derived_target_name = None

    detected_dates = detect_date_columns(work_df)
    target_options = ["(Auto-detect)"] + list(work_df.columns)
    default_target_idx = (
        target_options.index(derived_target_name)
        if derived_target_name and derived_target_name in target_options
        else 0
    )

    c1, c2, c3 = st.columns([2, 2, 1.5])
    with c1:
        target_choice = st.selectbox(
            "Target column",
            options=target_options,
            index=default_target_idx,
        )
    with c2:
        time_options = ["(None)"] + list(work_df.columns)
        default_time_idx = (1 + list(work_df.columns).index(detected_dates[0])) if detected_dates else 0
        time_choice = st.selectbox(
            "Time column (optional)",
            options=time_options,
            index=default_time_idx,
        )
    with c3:
        use_time_split = st.checkbox(
            "Use time-based split",
            value=False,
            disabled=(time_choice == "(None)"),
            help="Chronologically split train/test and use TimeSeriesSplit CV.",
        )

    # Pre-launch / post-outcome leakage gate
    exclude_target = {target_choice} if target_choice != "(Auto-detect)" else set()
    suspect_post_outcome = detect_post_outcome_columns(list(work_df.columns), exclude=exclude_target)
    if suspect_post_outcome:
        st.warning(
            "**Possible post-outcome / future-leakage columns detected:** "
            + ", ".join(f"`{c}`" for c in suspect_post_outcome)
            + ". If you are predicting **before launch**, drop them in **Override Controls** below."
        )

    with st.expander("Override Controls / Known-at-Launch Gate", expanded=bool(suspect_post_outcome)):
        feature_candidates = [c for c in work_df.columns if c != target_choice]
        default_drop = [
            c for c in st.session_state.get("override_drop", []) if c in feature_candidates
        ]
        drop_cols = st.multiselect(
            "Force drop columns (e.g. post-outcome fields not known at launch)",
            options=feature_candidates,
            default=default_drop,
            key="override_drop",
            help="Tip: drop fields like Votes, Aggregate rating, Rating color, Rating text when predicting for a new launch.",
        )
        keep_cols = st.multiselect(
            "Keep flagged columns (override leakage/ID blocks)",
            options=feature_candidates,
            default=[c for c in st.session_state.get("override_keep", []) if c in feature_candidates],
            key="override_keep",
        )

    run_clicked = st.button("Run AI Data Scientist", type="primary", width="stretch")

    if run_clicked:
        overrides = UserOverrides(
            keep_columns=list(keep_cols),
            drop_columns=list(drop_cols),
            force_time_split=bool(use_time_split) if time_choice != "(None)" else False,
            time_column=None if time_choice == "(None)" else time_choice,
        )
        selected_target = None if target_choice == "(Auto-detect)" else target_choice
        selected_time = None if time_choice == "(None)" else time_choice

        status_box = st.status("Running 7 agents...", expanded=True)
        log_placeholder = status_box.empty()

        def _on_update(live_state: RunState) -> None:
            if live_state.decision_log:
                latest = live_state.decision_log[-1]
                status_box.update(label=f"Agent: {latest.agent} — {latest.decision}")
                log_rows = [
                    {"Agent": e.agent, "Decision": e.decision, "Reason": e.reason}
                    for e in live_state.decision_log
                ]
                log_placeholder.dataframe(
                    pd.DataFrame(log_rows), width="stretch", hide_index=True
                )

        try:
            orch = Orchestrator(
                max_rows=int(max_rows),
                test_size=float(test_pct) / 100.0,
                random_state=int(random_state),
            )
            artifact = orch.run(
                df=work_df,
                problem=problem,
                dataset_name=dataset_name,
                selected_target=selected_target,
                selected_time_column=selected_time,
                use_time_split=bool(use_time_split) if selected_time else False,
                overrides=overrides,
                on_update=_on_update,
            )
            st.session_state["run_artifact"] = artifact
            st.session_state.pop("_oof_key", None)
            st.session_state.pop("_oof_result", None)
            status_box.update(label="Run complete!", state="complete", expanded=False)
        except DataValidationError as exc:
            status_box.update(label="Validation issue", state="error", expanded=True)
            st.error(str(exc))
            return
        except Exception:
            status_box.update(label="Run failed", state="error", expanded=True)
            st.error(
                "Something went wrong while running the modeling pipeline. "
                "Please double-check your target column, overrides, and dataset values."
            )
            return

    if "run_artifact" in st.session_state:
        _render_results(st.session_state["run_artifact"])


if __name__ == "__main__":
    main()
