"""Framer agent: selects target, task type, and optional time column."""

from __future__ import annotations

import re

import pandas as pd

from agents.base import Agent
from core.data import DataValidationError, detect_date_columns, prepare_target_and_dedupe
from core.schemas import FramerDecision, RunState, TaskType


def _match_target_from_problem(problem: str, columns: list[str]) -> str | None:
    if not problem or not problem.strip():
        return None
    text = problem.lower()
    # Prefer exact longest column-name match bounded by non-alphanumeric characters
    for col in sorted(columns, key=len, reverse=True):
        c_low = col.lower().strip()
        if not c_low:
            continue
        pattern = r"(?<![a-z0-9_])" + re.escape(c_low) + r"(?![a-z0-9_])"
        if re.search(pattern, text):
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
                if matched:
                    chosen_target = matched
                    reason = f"Rule-based fallback matched column '{matched}' mentioned in the problem description."
                else:
                    raise DataValidationError(
                        "Could not automatically determine the target column from your problem description. "
                        "Please select the target column explicitly in the dropdown."
                    )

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
