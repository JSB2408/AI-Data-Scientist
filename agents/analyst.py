"""Analyst agent: profiles training data and produces up to 5 concise insights."""

from __future__ import annotations

import pandas as pd

from agents.base import Agent
from core.data import profile_dataframe
from core.schemas import AnalystDecision, RunState


def _fallback_insights(state: RunState) -> list[str]:
    p = state.profile
    insights: list[str] = []
    insights.append(
        f"Training split has {p.get('n_rows', 0):,} rows and {p.get('n_cols', 0)} columns "
        f"({state.original_rows:,} total uploaded rows; {state.duplicates:,} exact duplicates removed before splitting)."
    )

    ti = p.get("target_info", {})
    if ti.get("class_counts"):
        counts = ti["class_counts"]
        ratio = ti.get("minority_ratio", 1.0)
        summary_counts = ", ".join(f"{k}: {v}" for k, v in list(counts.items())[:5])
        balance_note = "imbalanced" if ratio < 0.4 else "reasonably balanced"
        insights.append(f"Target '{state.target}' is {balance_note} ({summary_counts}).")
    elif "mean" in ti:
        insights.append(
            f"Target '{state.target}' spans {ti.get('min')} to {ti.get('max')} "
            f"(mean {ti.get('mean')}, median {ti.get('median')})."
        )

    high_miss = p.get("high_missing_columns", [])
    empty_cols = p.get("empty_columns", [])
    if empty_cols or high_miss:
        parts = []
        if empty_cols:
            parts.append(f"{len(empty_cols)} empty column(s)")
        if high_miss:
            parts.append(f"{len(high_miss)} column(s) with >=50% missing values")
        insights.append("Missing data detected: " + " and ".join(parts) + ".")

    num_text = p.get("numeric_text_columns", [])
    dates = p.get("date_columns", [])
    if num_text or dates:
        notes = []
        if num_text:
            notes.append(f"numeric values stored as text in {', '.join(num_text[:3])}")
        if dates:
            notes.append(f"date column(s) {', '.join(dates[:3])}")
        insights.append("Special column types found: " + "; ".join(notes) + ".")

    corrs = p.get("top_correlations", {})
    if corrs:
        top_items = list(corrs.items())[:3]
        corr_str = ", ".join(f"{k} (r={v:.2f})" for k, v in top_items)
        insights.append(f"Strongest linear correlations with target on training data: {corr_str}.")
    elif len(insights) < 5:
        const_cols = p.get("constant_columns", [])
        if const_cols:
            insights.append(
                f"Detected {len(const_cols)} constant column(s) carrying no predictive signal."
            )

    return insights[:5]


class AnalystAgent(Agent):
    name = "Analyst"

    def run(self, state: RunState, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        train_df = X_train.copy()
        if state.target:
            train_df[state.target] = y_train.values

        profile = profile_dataframe(train_df, target=state.target, task=state.task)
        state.profile = profile
        state.numeric_text_columns = list(profile.get("numeric_text_columns", []))
        state.date_columns = list(profile.get("date_columns", []))

        llm_decision = self.ask_llm(
            state,
            system_prompt=(
                "Write up to 5 brief, specific data-quality and modeling insights from these "
                "training-set summary statistics. Reference only columns present in the profile."
            ),
            payload={
                "problem": state.problem[:500],
                "target": state.target,
                "task": state.task,
                "profile": profile,
                "duplicates_removed": state.duplicates,
            },
            schema=AnalystDecision,
        )

        if llm_decision and llm_decision.insights:
            state.insights = llm_decision.insights[:5]
            reason = llm_decision.reason or "LLM synthesized insights from training profile summary."
        else:
            state.insights = _fallback_insights(state)
            reason = "Rule-based template insights generated from training-set statistics."

        self.log(
            state,
            decision=f"Generated {len(state.insights)} dataset insight(s).",
            reason=reason,
        )
