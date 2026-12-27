"""Auditor agent: fixed deterministic leakage and overfitting checks (no LLM)."""

from __future__ import annotations

import pandas as pd

from agents.base import Agent
from core.audit import run_leakage_audit
from core.schemas import AuditFinding, RunState


class AuditorAgent(Agent):
    name = "Auditor"

    def run(
        self,
        state: RunState,
        X_train_full: pd.DataFrame,
        y_train: pd.Series,
    ) -> list[str]:
        assert state.task is not None
        keep_overrides = set(state.overrides.keep_columns)
        active_set = set(state.features)
        # Do not re-run single-column CV scoring on columns already dropped as constants / >90% missing / user-dropped.
        # Still let ID-column detection surface blocked IDs in findings.
        already_dropped_for_cv = {
            c for c in X_train_full.columns if c not in active_set and c not in state.blocked
        }

        findings, newly_blocked_all = run_leakage_audit(
            X_train=X_train_full,
            y_train=y_train,
            task=state.task,
            split_strategy=state.split_strategy,
            duplicates_removed=state.duplicates,
            cv_results=state.cv_results,
            best_model_name=state.best_model,
            date_cols=state.date_columns,
            numeric_text_cols=state.numeric_text_columns,
            keep_overrides=keep_overrides,
            already_dropped=already_dropped_for_cv,
            random_state=state.random_state,
        )

        # Ensure previously blocked leakage columns remain explicitly listed in findings
        existing_cols = {(f.column, f.check) for f in findings}
        for col in state.blocked:
            if col in X_train_full.columns and col not in keep_overrides:
                if not any(f.column == col and f.blocked for f in findings):
                    findings.append(
                        AuditFinding(
                            column=col,
                            check="Blocked leakage column",
                            severity="high",
                            evidence=f"Column '{col}' was blocked in an earlier audit pass and excluded from modeling.",
                            action="drop",
                            action_label="Blocked (leakage)",
                            override_hint=(
                                f"Add '{col}' to 'Keep flagged columns' in Overrides and rerun if this feature is truly available before prediction time."
                            ),
                            blocked=True,
                        )
                    )
                    existing_cols.add((col, "Blocked leakage column"))

        # Retry only for columns that are STILL active features in the current model
        newly_blocked_active = [c for c in newly_blocked_all if c in active_set]
        state.audit_findings = findings
        state.used_llm[self.name] = False

        if newly_blocked_active:
            self.log(
                state,
                decision=f"Leakage detected — blocking: {', '.join(newly_blocked_active)}.",
                reason="Deterministic training-CV audit flagged suspect columns exceeding leakage thresholds.",
            )
        else:
            high_count = sum(1 for f in findings if f.severity == "high")
            warn_count = sum(1 for f in findings if f.severity == "medium")
            self.log(
                state,
                decision=f"Audit complete ({len(findings)} finding(s): {high_count} high, {warn_count} medium).",
                reason="No new unblocked leakage columns detected in the active feature set.",
            )

        return newly_blocked_active
