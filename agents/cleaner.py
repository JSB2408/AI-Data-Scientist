"""Cleaner agent: chooses imputation, outlier clipping, rare-category grouping, and type repair."""

from __future__ import annotations

from agents.base import Agent
from core.schemas import CleanerDecision, CleaningPlan, RunState


def _fallback_plan(state: RunState) -> CleaningPlan:
    num_summary = state.profile.get("numeric_summary", {})
    has_heavy_outliers = any(
        info.get("outlier_pct", 0.0) >= 10.0 for info in num_summary.values()
    )
    outlier_strategy = "clip_iqr" if has_heavy_outliers else "none"
    reason = (
        "Median numeric imputation, 'missing' category fill, rare-category grouping (2%), "
        + ("IQR outlier clipping (heavy outliers detected)." if has_heavy_outliers else "no outlier clipping.")
    )
    return CleaningPlan(
        numeric_impute="median",
        categorical_impute="missing",
        outlier_strategy=outlier_strategy,
        rare_category_min_freq=0.02,
        extract_date_parts=True,
        repair_numeric_text=True,
        reason=reason,
    )


class CleanerAgent(Agent):
    name = "Cleaner"

    def run(self, state: RunState) -> CleaningPlan:
        llm_decision = self.ask_llm(
            state,
            system_prompt=(
                "Choose a data cleaning strategy for a scikit-learn Pipeline fitted on training data only. "
                "Prefer 'median' numeric imputation and 'missing' categorical imputation unless statistics "
                "justify an alternative. Use 'clip_iqr' only when outliers are substantial."
            ),
            payload={
                "task": state.task,
                "missing_pct": state.profile.get("missing_pct", {}),
                "numeric_summary": state.profile.get("numeric_summary", {}),
                "categorical_summary": state.profile.get("categorical_summary", {}),
                "numeric_text_columns": state.numeric_text_columns,
                "date_columns": state.date_columns,
            },
            schema=CleanerDecision,
        )

        if llm_decision is not None:
            plan = CleaningPlan(
                numeric_impute=llm_decision.numeric_impute,
                categorical_impute=llm_decision.categorical_impute,
                outlier_strategy=llm_decision.outlier_strategy,
                rare_category_min_freq=llm_decision.rare_category_min_freq,
                extract_date_parts=llm_decision.extract_date_parts,
                repair_numeric_text=llm_decision.repair_numeric_text,
                reason=llm_decision.reason or "LLM-selected cleaning strategy.",
            )
            reason = plan.reason
        else:
            plan = _fallback_plan(state)
            reason = f"Rule-based fallback: {plan.reason}"

        state.cleaning_plan = plan
        self.log(
            state,
            decision=(
                f"num_impute={plan.numeric_impute}, cat_impute={plan.categorical_impute}, "
                f"outliers={plan.outlier_strategy}, rare_min_freq={plan.rare_category_min_freq}"
            ),
            reason=reason,
        )
        return plan
