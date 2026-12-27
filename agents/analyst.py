"""Analyst agent: profiles training data and builds named, actionable insights + Insight Cards."""

from __future__ import annotations

import pandas as pd

from agents.base import Agent
from core.data import profile_dataframe
from core.schemas import AnalystDecision, RunState


def _build_insight_cards(state: RunState) -> list[dict[str, str]]:
    p = state.profile
    cards: list[dict[str, str]] = []

    # 1. Target balance / distribution card
    ti = p.get("target_info", {})
    if ti.get("class_counts"):
        counts = ti["class_counts"]
        ratio = ti.get("minority_ratio", 1.0)
        top_str = ", ".join(f"{k}: {v:,}" for k, v in list(counts.items())[:5])
        if ratio < 0.4:
            smallest_k = min(counts, key=counts.get)
            cards.append(
                {
                    "title": f"Imbalanced Target ('{state.target}')",
                    "severity": "warn",
                    "body": (
                        f"Class counts — {top_str}. Minority class '{smallest_k}' has {counts[smallest_k]:,} rows "
                        f"({ratio * 100:.1f}% of the largest class), so Macro F1 / PR AUC matters more than raw accuracy."
                    ),
                }
            )
        else:
            cards.append(
                {
                    "title": f"Balanced Target ('{state.target}')",
                    "severity": "info",
                    "body": f"Class counts — {top_str}.",
                }
            )
    elif "mean" in ti:
        cards.append(
            {
                "title": f"Target Range ('{state.target}')",
                "severity": "info",
                "body": f"Values span {ti.get('min')} to {ti.get('max')} (mean {ti.get('mean')}, median {ti.get('median')}).",
            }
        )

    # 2. Exact data hygiene card (names EVERY constant, empty, high-missing column)
    const_cols = p.get("constant_columns", [])
    empty_cols = p.get("empty_columns", [])
    high_miss = [c for c in p.get("high_missing_columns", []) if c not in empty_cols]
    hygiene_parts = []
    if const_cols:
        hygiene_parts.append(f"Constant: {', '.join(f'`{c}`' for c in const_cols[:5])}")
    if empty_cols:
        hygiene_parts.append(f"Empty (100% missing): {', '.join(f'`{c}`' for c in empty_cols[:5])}")
    if high_miss:
        hygiene_parts.append(f"High missing (≥50%): {', '.join(f'`{c}`' for c in high_miss[:5])}")
    if hygiene_parts:
        cards.append(
            {
                "title": "Data Hygiene Issues Found",
                "severity": "warn",
                "body": " · ".join(hygiene_parts) + ".",
            }
        )

    # 3. Post-outcome leakage risk card
    post_cols = p.get("post_outcome_columns", [])
    if post_cols:
        cards.append(
            {
                "title": "Possible Post-Outcome Columns",
                "severity": "high",
                "body": (
                    f"Detected {', '.join(f'`{c}`' for c in post_cols[:6])}. "
                    "Verify whether these exist at prediction time — if they are only known after launch/outcome, "
                    "drop them in the Override / Known-at-Launch controls."
                ),
            }
        )

    # 4. Mixed-currency warning card
    curr_warns = p.get("currency_warnings", [])
    if curr_warns:
        cards.append(
            {
                "title": "Mixed-Currency / Scale Risk",
                "severity": "warn",
                "body": curr_warns[0],
            }
        )

    # 5. Smart feature engineering card
    eng_parts = []
    ml_cols = p.get("multilabel_columns", [])
    geo_cols = p.get("geo_columns", [])
    num_text = p.get("numeric_text_columns", [])
    if ml_cols:
        eng_parts.append(f"Parsed comma-separated tags + count for {', '.join(f'`{c}`' for c in ml_cols[:3])}")
    if geo_cols:
        eng_parts.append(f"Computed training-only nearby venue density (1km/5km/5th-nearest) from {', '.join(f'`{c}`' for c in geo_cols)}")
    if num_text:
        eng_parts.append(f"Repaired numeric text in {', '.join(f'`{c}`' for c in num_text[:3])}")
    if eng_parts:
        cards.append(
            {
                "title": "Automatic Feature Engineering",
                "severity": "ok",
                "body": "; ".join(eng_parts) + ".",
            }
        )

    return cards


def _fallback_insights(state: RunState) -> list[str]:
    p = state.profile
    insights: list[str] = []
    insights.append(
        f"Training split has {p.get('n_rows', 0):,} rows × {p.get('n_cols', 0)} columns "
        f"({state.original_rows:,} total uploaded; {state.duplicates:,} exact duplicates removed pre-split)."
    )

    const_cols = p.get("constant_columns", [])
    empty_cols = p.get("empty_columns", [])
    if const_cols or empty_cols:
        parts = []
        if const_cols:
            parts.append(f"constant column(s): {', '.join(const_cols[:4])}")
        if empty_cols:
            parts.append(f"empty column(s): {', '.join(empty_cols[:4])}")
        insights.append("Unusable columns detected — " + "; ".join(parts) + ".")

    post_cols = p.get("post_outcome_columns", [])
    if post_cols:
        insights.append(
            f"Leakage caution — possible post-outcome column(s): {', '.join(post_cols[:5])}. "
            "Confirm they are known at prediction time."
        )

    curr_warns = p.get("currency_warnings", [])
    if curr_warns:
        insights.append(curr_warns[0])

    ml_cols = p.get("multilabel_columns", [])
    geo_cols = p.get("geo_columns", [])
    if ml_cols or geo_cols:
        parts = []
        if ml_cols:
            parts.append(f"multi-label tags in {', '.join(ml_cols[:2])}")
        if geo_cols:
            parts.append(f"geo coordinates ({', '.join(geo_cols)})")
        insights.append("Rich features enabled: " + " and ".join(parts) + ".")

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
        state.multilabel_columns = list(profile.get("multilabel_columns", []))
        state.geo_columns = list(profile.get("geo_columns", []))
        state.currency_warnings = list(profile.get("currency_warnings", []))
        state.post_outcome_warnings = list(profile.get("post_outcome_columns", []))
        state.insight_cards = _build_insight_cards(state)

        llm_decision = self.ask_llm(
            state,
            system_prompt=(
                "Write up to 5 brief, specific data-quality and modeling insights from these "
                "training-set summary statistics. Name specific columns when flagging constants, "
                "missingness, currency mismatches, or post-outcome leakage risks."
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
            reason = "Rule-based insights naming specific columns, leakage risks, and engineered features."

        self.log(
            state,
            decision=f"Generated {len(state.insights)} insight(s) and {len(state.insight_cards)} insight card(s).",
            reason=reason,
        )
