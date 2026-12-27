"""Framer agent: selects target, task type, and optional time column."""

from __future__ import annotations

import re

import pandas as pd

from agents.base import Agent
from core.data import DataValidationError, detect_date_columns, prepare_target_and_dedupe
from core.schemas import FramerDecision, RunState, TaskType


def _extract_prediction_clause(problem: str) -> str:
    """Isolate the text describing WHAT to predict, stripping 'Given its ...' input feature lists."""
    text = problem.strip()
    # Strip leading "Given ... ," or "Given ... predict" input-feature clauses
    m_pred = re.search(
        r"\b(predict|estimate|forecast|classify|determine|identify\s+whether|detect)\b[:\s]*(.+)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_pred:
        clause = m_pred.group(2)
        # Drop any trailing "using/from/based on ..." clause that lists inputs
        clause = re.split(
            r"\b(using|from|based\s+on|given\s+its|given\s+the)\b",
            clause,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        return clause.strip()
    # No explicit predict verb: strip 'given ...' clauses so inputs aren't mistaken for targets
    cleaned = re.sub(
        r"\bgiven\b[^.!?\n]*?(?:[,.;:\n]|$)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _detect_derived_question_hint(problem: str) -> str | None:
    """Detect conditional / threshold target language (e.g. 'score 3.5 or higher', 'get a rating at all')."""
    if re.search(r"\b(\d+(?:\.\d+)?)\s*(or\s+higher|or\s+more|or\s+lower|or\s+less|above|below|at\s+least)\b", problem, re.IGNORECASE):
        return (
            "Your problem description appears to ask for a derived threshold target (e.g. rating >= 3.5 or rating > 0). "
            "Use the 'Build Derived Target' controls or pick the exact target column before running."
        )
    if re.search(r"\b(at\s+all|gets?\s+rated|will\s+it\s+get)\b", problem, re.IGNORECASE):
        return (
            "Your problem description appears to ask a binary outcome question (e.g. whether a record gets rated at all). "
            "Use the 'Build Derived Target' controls or pick the exact target column before running."
        )
    return None


def _match_target_from_problem(problem: str, columns: list[str]) -> str | None:
    if not problem or not problem.strip():
        return None
    pred_clause = _extract_prediction_clause(problem).lower()
    if not pred_clause:
        return None
    # If the prediction clause is a derived threshold question without an exact target column,
    # do NOT guess an input feature column.
    for col in sorted(columns, key=len, reverse=True):
        c_low = col.lower().strip()
        if not c_low:
            continue
        pattern = r"(?<![a-z0-9_])" + re.escape(c_low) + r"(?![a-z0-9_])"
        if re.search(pattern, pred_clause):
            return col
    return None


class FramerAgent(Agent):
    name = "Framer"

    def run(
        self,
        state: RunState,
        df: pd.DataFrame,
        selected_target: str | None = None,
        selected_time_column: str | None = None,
    ) -> pd.DataFrame:
        columns = list(df.columns)
        detected_dates = detect_date_columns(df)

        chosen_target = selected_target if (selected_target and selected_target in columns) else None
        chosen_task: TaskType | None = None
        chosen_time = (
            selected_time_column
            if (selected_time_column and selected_time_column in columns)
            else state.overrides.time_column
        )
        if chosen_time and chosen_time not in columns:
            chosen_time = None
        reason = ""

        if chosen_target is not None:
            reason = f"Using user-selected target column '{chosen_target}'."
        else:
            llm_decision = self.ask_llm(
                state,
                system_prompt=(
                    "Identify the target column to predict, the task type "
                    "('binary', 'multiclass', or 'regression'), and an optional time_column "
                    "for chronological splitting. Only pick from the provided column names."
                ),
                payload={
                    "problem": state.problem[:1000],
                    "columns": columns,
                    "dtypes": {c: str(df[c].dtype) for c in columns},
                    "nunique": {c: int(df[c].nunique(dropna=True)) for c in columns},
                    "date_columns": detected_dates,
                },
                schema=FramerDecision,
            )
            if llm_decision and llm_decision.target in columns:
                chosen_target = llm_decision.target
                chosen_task = llm_decision.task
                if not chosen_time and llm_decision.time_column in columns and llm_decision.time_column != chosen_target:
                    chosen_time = llm_decision.time_column
                reason = llm_decision.reason or f"LLM selected target '{chosen_target}' from problem description."
            else:
                if llm_decision and llm_decision.target:
                    state.warnings.append(
                        f"Framer: LLM suggested unknown column '{llm_decision.target}'; falling back to rules."
                    )
                    state.used_llm[self.name] = False
                matched = _match_target_from_problem(state.problem, columns)
                derived_hint = _detect_derived_question_hint(state.problem)
                if derived_hint and matched is None:
                    raise DataValidationError(derived_hint)
                if matched:
                    chosen_target = matched
                    reason = f"Rule-based fallback matched column '{matched}' in the prediction clause (ignoring input-feature lists)."
                else:
                    msg = (
                        "Could not automatically determine the target column from your problem description. "
                        "Please select the target column explicitly in the dropdown."
                    )
                    if derived_hint:
                        msg = derived_hint
                    raise DataValidationError(msg)

        if not chosen_time and detected_dates:
            non_target_dates = [c for c in detected_dates if c != chosen_target]
            if non_target_dates:
                chosen_time = non_target_dates[0]

        cleaned_df, task, classes, dups_removed, dropped_missing_target = prepare_target_and_dedupe(
            df, target=chosen_target, requested_task=chosen_task
        )

        state.target = chosen_target
        state.task = task
        state.classes = classes
        state.time_column = chosen_time if chosen_time != chosen_target else None
        state.duplicates = dups_removed
        state.dropped_missing_target = dropped_missing_target
        state.date_columns = [c for c in detect_date_columns(cleaned_df, exclude={chosen_target})]

        if dups_removed > 0:
            state.warnings.append(
                f"Removed {dups_removed:,} exact duplicate row(s) before train/test splitting."
            )
        if dropped_missing_target > 0:
            state.warnings.append(
                f"Dropped {dropped_missing_target:,} row(s) with missing target '{chosen_target}'."
            )

        self.log(
            state,
            decision=(
                f"target='{chosen_target}', task='{task}'"
                + (f", time_column='{state.time_column}'" if state.time_column else "")
            ),
            reason=(
                f"{reason} Removed {dropped_missing_target} missing-target row(s) "
                f"and {dups_removed} exact duplicate row(s)."
            ),
        )
        return cleaned_df
