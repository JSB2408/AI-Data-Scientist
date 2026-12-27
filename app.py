"""AI Data Scientist — Streamlit UI (screen only, no ML logic)."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agents.llm import LLMClient
from core.data import (
    DEFAULT_MAX_ROWS,
    MAX_UPLOAD_BYTES,
    DataValidationError,
    detect_date_columns,
    load_table,
)
from core.export import (
    export_markdown_report,
    generate_training_script,
    serialize_model_joblib,
)
from core.report import (
    make_cv_comparison_figure,
    make_feature_importance_figure,
    make_target_distribution_figure,
)
from core.schemas import RunState, UserOverrides
from orchestrator import Orchestrator, RunArtifact

load_dotenv(override=False)

st.set_page_config(
    page_title="AI Data Scientist",
    page_icon="🔬",
    layout="wide",
)


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_load_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    return load_table(file_bytes, filename=filename, max_upload_bytes=MAX_UPLOAD_BYTES)


def _llm_status_label() -> tuple[bool, str]:
    client = LLMClient()
    if client.available:
        return True, f"LLM active (`{client.model}`)"
    return False, "Rule-based fallback mode (no API key needed)"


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


def _render_results(artifact: RunArtifact) -> None:
    state = artifact.state

    st.divider()
    st.header("Results")

    # Key metrics banner
    c1, c2, c3, c4 = st.columns(4)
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
    c3.metric("Winning Model", str(state.best_model or "—"))
    c4.metric(
        "Features Kept / Dropped",
        f"{len(state.features)} / {len(state.dropped)}",
    )

    if state.warnings:
        with st.expander(f"Run notices ({len(state.warnings)})", expanded=False):
            for w in state.warnings:
                st.warning(w)

    tabs = st.tabs(
        [
            "Summary & Charts",
            f"Leakage Audit ({len(state.audit_findings)})",
            "Decision Log",
            "Dropped Columns & Model Card",
            "Downloads",
        ]
    )

    # Tab 1: Summary & Charts
    with tabs[0]:
        st.subheader("Executive Summary")
        st.markdown(state.summary)

        if state.insights:
            st.subheader("Dataset Insights (Training Split)")
            for ins in state.insights:
                st.markdown(f"- {ins}")

        col_a, col_b = st.columns(2)
        with col_a:
            cv_fig = make_cv_comparison_figure(state)
            if cv_fig is not None:
                st.pyplot(cv_fig, width="stretch")
        with col_b:
            imp_fig = make_feature_importance_figure(state)
            if imp_fig is not None:
                st.pyplot(imp_fig, width="stretch")
            else:
                tgt_fig = make_target_distribution_figure(artifact.y_train, state)
                st.pyplot(tgt_fig, width="stretch")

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
                        "Tuned": "Yes" if r.is_tuned else "No",
                        "Seconds": r.fit_seconds,
                    }
                    for r in state.cv_results
                ]
            )
            st.dataframe(cv_df, width="stretch", hide_index=True)

    # Tab 2: Leakage Audit
    with tabs[1]:
        st.subheader("Leakage & Overfitting Audit")
        st.caption(
            "All checks run strictly on training data (cross-validation). "
            "The holdout test set is never inspected."
        )
        if not state.audit_findings:
            st.success("No leakage or overfitting issues were flagged.")
        else:
            for f in state.audit_findings:
                badge = {"high": "🚨 HIGH", "medium": "⚠️ MEDIUM", "info": "ℹ️ INFO"}[f.severity]
                col_label = f"`{f.column}`" if f.column else "Dataset / Model"
                st.markdown(f"**{badge} — {f.check}** ({col_label}) · Action: **{f.action_label}**")
                st.markdown(f"- **Evidence:** {f.evidence}")
                st.markdown(f"- **How to override:** {f.override_hint}")
                st.divider()

    # Tab 3: Decision Log
    with tabs[2]:
        st.subheader("Agent Decision Log")
        _render_decision_log(state)

    # Tab 4: Dropped Columns & Model Card
    with tabs[3]:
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

    # Tab 5: Downloads
    with tabs[4]:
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
    st.title("AI Data Scientist")
    st.caption(
        "Upload a CSV or Excel dataset and describe the problem. Seven agents frame, analyze, clean, "
        "select features, train models, audit for leakage, and report."
    )

    llm_ok, llm_label = _llm_status_label()
    with st.sidebar:
        st.header("Run Settings")
        if llm_ok:
            st.success(llm_label)
        else:
            st.info(llm_label)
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
            "Non-negotiable safeguards: test set split before fitting; no raw rows sent to LLM; "
            "no LLM-generated code executed."
        )

    uploaded = st.file_uploader(
        f"Upload dataset (CSV or Excel, max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded is None:
        st.info(
            "Upload a `.csv`, `.xlsx`, or `.xls` file to get started. "
            "Try one of the sample datasets in `data/` if you're testing locally."
        )
        return

    file_bytes = uploaded.getvalue()
    file_sig = hashlib.sha256(file_bytes).hexdigest()[:16]

    try:
        df = _cached_load_table(file_bytes, uploaded.name)
    except DataValidationError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to read the uploaded file. Please confirm it is a valid CSV or Excel spreadsheet.")
        return

    if st.session_state.get("last_file_sig") != file_sig:
        st.session_state["last_file_sig"] = file_sig
        st.session_state.pop("run_artifact", None)
        st.session_state["override_keep"] = []
        st.session_state["override_drop"] = []

    st.success(f"Loaded **{uploaded.name}** — {len(df):,} rows × {len(df.columns)} columns.")
    if len(df) > int(max_rows):
        st.info(
            f"This file has {len(df):,} rows; {int(max_rows):,} rows will be deterministically sampled for training."
        )

    with st.expander("Data Preview (first 20 rows)", expanded=True):
        st.dataframe(df.head(20), width="stretch")

    st.subheader("Configure Run")
    problem = st.text_area(
        "Describe your problem",
        placeholder="e.g., Predict customer churn before renewal so the retention team can reach out.",
        height=90,
    )

    detected_dates = detect_date_columns(df)
    c1, c2, c3 = st.columns([2, 2, 1.5])
    with c1:
        target_choice = st.selectbox(
            "Target column",
            options=["(Auto-detect)"] + list(df.columns),
        )
    with c2:
        time_options = ["(None)"] + list(df.columns)
        default_time_idx = (1 + list(df.columns).index(detected_dates[0])) if detected_dates else 0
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

    with st.expander("Override Controls (optional)", expanded=False):
        feature_candidates = [c for c in df.columns if c != target_choice]
        keep_cols = st.multiselect(
            "Keep flagged columns (override leakage/ID blocks)",
            options=feature_candidates,
            default=[c for c in st.session_state.get("override_keep", []) if c in feature_candidates],
            key="override_keep",
        )
        drop_cols = st.multiselect(
            "Force drop columns",
            options=feature_candidates,
            default=[c for c in st.session_state.get("override_drop", []) if c in feature_candidates],
            key="override_drop",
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
                df=df,
                problem=problem,
                dataset_name=uploaded.name,
                selected_target=selected_target,
                selected_time_column=selected_time,
                use_time_split=bool(use_time_split) if selected_time else False,
                overrides=overrides,
                on_update=_on_update,
            )
            st.session_state["run_artifact"] = artifact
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
