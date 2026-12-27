"""Feature agent: drops IDs, constants, >90% missing, blocked leaks, and optional LLM exclusions."""

from __future__ import annotations

import pandas as pd

from agents.base import Agent
from core.audit import detect_id_columns
from core.data import DataValidationError
from core.schemas import FeatureDecision, RunState

MAX_MISSING_RATIO = 0.90


class FeatureAgent(Agent):
    name = "Feature"

    def run(self, state: RunState, X_train: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
        keep_overrides = set(state.overrides.keep_columns)
        drop_overrides = set(state.overrides.drop_columns)
        blocked_set = set(state.blocked)

        dropped: dict[str, str] = {}
        all_cols = list(X_train.columns)

        # 1. Hard deterministic rules (always apply)
        id_cols = detect_id_columns(X_train, date_cols=state.date_columns)
        for col in all_cols:
            if col in drop_overrides:
                dropped[col] = "Dropped by user override."
                continue
            if col in blocked_set and col not in keep_overrides:
                dropped[col] = "Blocked by leakage audit."
                continue
            missing_frac = float(X_train[col].isna().mean())
            if missing_frac > MAX_MISSING_RATIO:
                dropped[col] = f"More than 90% missing values ({missing_frac * 100:.1f}% missing)."
                continue
            if X_train[col].nunique(dropna=True) <= 1:
                dropped[col] = "Constant column (only 0 or 1 unique value in training data)."
                continue
            if col in id_cols and col not in keep_overrides:
                dropped[col] = f"ID-like column: {id_cols[col]}"
                continue

        remaining = [c for c in all_cols if c not in dropped]

        # 2. Optional LLM suggestions on remaining columns (strictly validated)
        llm_excluded_note = ""
        if len(remaining) > 1:
            llm_decision = self.ask_llm(
                state,
                system_prompt=(
                    "Review the remaining candidate feature columns and optionally exclude any that are "
                    "clearly unhelpful identifiers, redundant, or post-outcome leakage given the problem. "
                    "Only return column names from the provided candidate list. Never exclude all columns."
                ),
                payload={
                    "problem": state.problem[:500],
                    "target": state.target,
                    "candidate_columns": remaining,
                    "missing_pct": {c: state.profile.get("missing_pct", {}).get(c, 0.0) for c in remaining},
                    "nunique": {c: state.profile.get("nunique", {}).get(c, 0) for c in remaining},
                },
                schema=FeatureDecision,
            )
            if llm_decision is not None:
                valid_set = set(remaining)
                accepted: list[str] = []
                unknown: list[str] = []
                for col in llm_decision.exclude_columns:
                    if col not in valid_set:
                        unknown.append(col)
                        continue
                    if col in keep_overrides:
                        continue
                    # Never let LLM drop the last remaining feature
                    if len(remaining) - len(accepted) <= 1:
                        break
                    accepted.append(col)
                if unknown:
                    state.warnings.append(
                        f"Feature: Ignored unknown column(s) suggested by LLM: {', '.join(unknown[:5])}."
                    )
                    state.used_llm[self.name] = False
                for col in accepted:
                    why = llm_decision.reasons.get(col) or llm_decision.reason or "Excluded by Feature agent."
                    dropped[col] = why
                if accepted:
                    remaining = [c for c in remaining if c not in dropped]
                    llm_excluded_note = f" LLM also excluded: {', '.join(accepted)}."

        if not remaining:
            raise DataValidationError(
                "No usable feature columns remain after dropping IDs, constants, high-missing, and blocked columns. "
                "Use the Overrides panel to keep at least one feature column."
            )

        state.features = remaining
        state.dropped = dropped

        self.log(
            state,
            decision=f"Selected {len(remaining)} feature(s); dropped {len(dropped)} column(s).",
            reason=(
                (f"Dropped: {', '.join(list(dropped.keys())[:8])}. " if dropped else "No columns dropped. ")
                + f"Rules enforce ID, constant, >90% missing, and leakage blocks.{llm_excluded_note}"
            ),
        )
        return remaining, dropped
