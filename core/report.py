"""Reporting helpers: model card, plain-English template summary, Markdown report, and charts."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.schemas import RunState


def _score_comparison_text(state: RunState) -> str:
    if state.test_score is None or state.baseline_test_score is None:
        return "Test evaluation is not yet available."
    metric = state.metric_name
    t_score = state.test_score
    b_score = state.baseline_test_score
    if state.metric_higher_is_better:
        delta = t_score - b_score
        verb = "outperformed" if delta > 0 else "did not beat"
        return (
            f"achieved holdout test **{metric} = {t_score:.4f}**, which {verb} the baseline "
            f"({b_score:.4f}, delta {delta:+.4f})"
        )
    delta = b_score - t_score
    verb = "reduced error vs" if delta > 0 else "did not beat"
    pct = (delta / b_score * 100.0) if b_score > 0 else 0.0
    return (
        f"achieved holdout test **{metric} = {t_score:.4f}**, which {verb} the baseline "
        f"({b_score:.4f}, error change {-delta:+.4f} / {-pct:+.1f}%)"
    )


def build_model_card(state: RunState) -> dict[str, Any]:
    return {
        "Dataset": state.dataset_name or "uploaded_dataset",
        "Task": state.task,
        "Target": state.target,
        "Classes": state.classes if state.classes else "Continuous (regression)",
        "Selected model": state.best_model,
        "Best hyperparameters": state.best_model_params or "Default",
        "Primary metric": state.metric_name,
        "Holdout test score": state.test_score,
        "Baseline test score": state.baseline_test_score,
        "Baseline CV score": state.baseline_score,
        "Split strategy": state.split_strategy,
        "Time column": state.time_column or "None",
        "Rows (original / sampled / train / test)": (
            f"{state.original_rows:,} / {state.sampled_rows:,} / {state.train_rows:,} / {state.test_rows:,}"
        ),
        "Duplicates removed pre-split": state.duplicates,
        "Features kept": len(state.features),
        "Columns dropped": len(state.dropped),
        "Leakage columns blocked": list(state.blocked),
        "Leakage retry loops": state.retry_count,
        "Random seed": state.random_state,
    }


def build_template_summary(state: RunState) -> tuple[str, list[str]]:
    comp = _score_comparison_text(state)
    high_findings = [f for f in state.audit_findings if f.severity == "high"]
    date_recs = [f for f in state.audit_findings if f.action == "recommend_time_split"]

    sentences = [
        f"Trained a **{state.task}** pipeline predicting **`{state.target}`** using a "
        f"**{state.split_strategy}** train/test split ({state.train_rows:,} train / {state.test_rows:,} test rows).",
        f"The winning model (**`{state.best_model}`**) {comp}.",
        f"Used **{len(state.features)}** feature(s) after dropping **{len(state.dropped)}** column(s) "
        f"(IDs, constants, >90% missing, overrides, or blocked leaks).",
    ]
    if state.blocked:
        sentences.append(
            f"The leakage audit blocked **{len(state.blocked)}** suspicious column(s): "
            f"{', '.join(f'`{c}`' for c in state.blocked)} and automatically retrained without them "
            f"({state.retry_count} retry pass(es))."
        )
    elif state.duplicates > 0:
        sentences.append(
            f"Removed **{state.duplicates:,}** exact duplicate row(s) before splitting to prevent train/test overlap."
        )
    else:
        sentences.append("No unblocked target leakage columns were detected in the active feature set.")

    recs: list[str] = []
    if date_recs:
        recs.append(
            f"Enable time-based splitting on `{date_recs[0].column}` if rows represent observations over time."
        )
    if high_findings:
        recs.append(
            "Verify the blocked leakage columns with domain owners to confirm whether they exist before prediction time."
        )
    if any(f.check == "Overfitting gap" for f in state.audit_findings):
        recs.append(
            "Address the train-vs-CV overfitting gap by collecting more training rows or dropping noisy columns."
        )
    if not recs:
        recs.append("Validate predictions on a fresh future cohort before deploying to production.")
    recs.append("Use the downloaded standalone Python script to reproduce these exact metrics in version control.")
    return " ".join(sentences), recs[:4]


def build_markdown_report(state: RunState) -> str:
    lines: list[str] = [
        f"# AI Data Scientist — Run Report",
        "",
        f"**Dataset:** `{state.dataset_name}`  ",
        f"**Target:** `{state.target}` (`{state.task}`)  ",
        f"**Best Model:** `{state.best_model}`  ",
        f"**Holdout Test {state.metric_name}:** `{state.test_score}` (baseline: `{state.baseline_test_score}`)",
        "",
        "## Executive Summary",
        "",
        state.summary or "No summary generated.",
        "",
    ]

    if state.problem:
        lines.extend(["## Problem Statement", "", state.problem, ""])

    if state.insights:
        lines.extend(["## Data Insights", ""])
        for item in state.insights:
            lines.append(f"- {item}")
        lines.append("")

    if state.cv_results:
        lines.extend(
            [
                "## Cross-Validation Results (Training Data Only)",
                "",
                f"| Model | CV {state.metric_name} | CV Std | Train {state.metric_name} | Tuned |",
                "| --- | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in state.cv_results:
            lines.append(
                f"| `{r.model_name}` | {r.cv_score:.4f} | {r.cv_std:.4f} | {r.train_score:.4f} | {'Yes' if r.is_tuned else 'No'} |"
            )
        lines.append("")

    lines.extend(["## Leakage & Overfitting Audit", ""])
    if state.audit_findings:
        lines.extend(
            [
                "| Check | Column | Severity | Action | Evidence | How to Override |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for f in state.audit_findings:
            col = f"`{f.column}`" if f.column else "—"
            lines.append(
                f"| {f.check} | {col} | {f.severity} | {f.action_label} | {f.evidence} | {f.override_hint} |"
            )
    else:
        lines.append("No issues flagged by the leakage audit.")
    lines.append("")

    if state.dropped:
        lines.extend(["## Dropped Columns", "", "| Column | Reason |", "| --- | --- |"])
        for col, reason in state.dropped.items():
            lines.append(f"| `{col}` | {reason} |")
        lines.append("")

    lines.extend(["## Model Card", "", "| Field | Value |", "| --- | --- |"])
    for k, v in state.model_card.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    if state.recommendations:
        lines.extend(["## Recommendations", ""])
        for rec in state.recommendations:
            lines.append(f"- {rec}")
        lines.append("")

    if state.decision_log:
        lines.extend(
            [
                "## Agent Decision Log",
                "",
                "| Time | Agent | Decision | Reason |",
                "| --- | --- | --- | --- |",
            ]
        )
        for entry in state.decision_log:
            lines.append(f"| {entry.time} | **{entry.agent}** | {entry.decision} | {entry.reason} |")
        lines.append("")

    return "\n".join(lines)


def make_cv_comparison_figure(state: RunState) -> plt.Figure | None:
    if not state.cv_results:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    names = [r.model_name for r in state.cv_results]
    cv_vals = [r.cv_score for r in state.cv_results]
    train_vals = [r.train_score for r in state.cv_results]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, train_vals, w, label="Train Score", color="#93c5fd")
    ax.bar(x + w / 2, cv_vals, w, label="CV Score", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(state.metric_name)
    direction = "higher is better" if state.metric_higher_is_better else "lower is better"
    ax.set_title(f"Train vs Cross-Validation {state.metric_name} ({direction})", fontsize=11)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def make_feature_importance_figure(state: RunState) -> plt.Figure | None:
    if not state.feature_importances:
        return None
    items = list(reversed(state.feature_importances[:12]))
    labels = [it["feature"] for it in items]
    vals = [it["importance"] for it in items]
    fig, ax = plt.subplots(figsize=(7.2, max(3.0, 0.32 * len(items) + 1.0)))
    ax.barh(labels, vals, color="#0f766e")
    method_label = (
        "permutation importance, training data"
        if state.feature_importance_method == "permutation_training"
        else "model-native, training data"
    )
    ax.set_xlabel("Relative importance")
    ax.set_title(f"Top Predicted-Driver Features ({method_label})", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def make_target_distribution_figure(y: pd.Series, state: RunState) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    if state.task in ("binary", "multiclass"):
        vc = y.astype(str).value_counts().sort_index()
        ax.bar(vc.index.tolist(), vc.values.tolist(), color="#4f46e5")
        ax.set_ylabel("Count")
        ax.set_title(f"Training Target Distribution: {state.target}", fontsize=11)
    else:
        vals = pd.to_numeric(y, errors="coerce").dropna()
        ax.hist(vals, bins=25, color="#4f46e5", edgecolor="white")
        ax.set_ylabel("Frequency")
        ax.set_title(f"Training Target Histogram: {state.target}", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig
