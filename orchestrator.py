"""Orchestrator: coordinates the seven agents with strict train/test isolation and leakage retries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd
from sklearn.pipeline import Pipeline

from agents.analyst import AnalystAgent
from agents.auditor import AuditorAgent
from agents.cleaner import CleanerAgent
from agents.feature import FeatureAgent
from agents.framer import FramerAgent
from agents.llm import LLMClient
from agents.modeller import ModellerAgent
from agents.reporter import ReporterAgent
from core.data import DEFAULT_MAX_ROWS, maybe_sample_rows, split_train_test
from core.pipeline import evaluate_once_on_test
from core.predict import build_input_schema
from core.schemas import RunState, UserOverrides

MAX_LEAKAGE_RETRIES = 2


@dataclass
class RunArtifact:
    """Outputs produced by a complete orchestrated run."""

    state: RunState
    pipeline: Pipeline
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


class Orchestrator:
    """Runs Framer -> split -> Analyst -> Cleaner -> [Feature -> Modeller -> Auditor]* -> Test -> Reporter."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        max_retries: int = MAX_LEAKAGE_RETRIES,
        max_rows: int = DEFAULT_MAX_ROWS,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> None:
        self.llm = llm if llm is not None else LLMClient()
        self.max_retries = max_retries
        self.max_rows = max_rows
        self.test_size = test_size
        self.random_state = random_state

        self.framer = FramerAgent(self.llm)
        self.analyst = AnalystAgent(self.llm)
        self.cleaner = CleanerAgent(self.llm)
        self.feature = FeatureAgent(self.llm)
        self.modeller = ModellerAgent(self.llm)
        self.auditor = AuditorAgent(llm=None)  # Auditor never uses an LLM
        self.reporter = ReporterAgent(self.llm)

    def run(
        self,
        df: pd.DataFrame,
        problem: str = "",
        dataset_name: str = "dataset.csv",
        selected_target: str | None = None,
        selected_time_column: str | None = None,
        use_time_split: bool | None = None,
        overrides: UserOverrides | None = None,
        on_update: Callable[[RunState], None] | None = None,
    ) -> RunArtifact:
        def notify() -> None:
            if on_update is not None:
                on_update(state)

        state = RunState(
            problem=problem.strip(),
            dataset_name=dataset_name,
            test_size=self.test_size,
            random_state=self.random_state,
            overrides=overrides or UserOverrides(),
        )

        # Optional deterministic row sampling for very large datasets
        work_df, original_rows, sampled_rows = maybe_sample_rows(
            df, max_rows=self.max_rows, random_state=self.random_state
        )
        state.original_rows = original_rows
        state.sampled_rows = sampled_rows
        if sampled_rows < original_rows:
            state.warnings.append(
                f"Sampled {sampled_rows:,} of {original_rows:,} rows deterministically (seed={self.random_state})."
            )

        # 1. Framer
        cleaned_df = self.framer.run(
            state,
            df=work_df,
            selected_target=selected_target,
            selected_time_column=selected_time_column,
        )
        notify()

        # 2. Split off holdout test set BEFORE fitting, profiling, selecting, or auditing anything.
        time_col = state.overrides.time_column or state.time_column
        effective_use_time = (
            state.overrides.force_time_split
            if state.overrides.force_time_split is not None
            else (bool(use_time_split) if use_time_split is not None else False)
        )
        X_train, X_test, y_train, y_test, split_strategy = split_train_test(
            cleaned_df,
            target=state.target or "",
            task=state.task or "binary",
            time_column=time_col,
            use_time_split=effective_use_time,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        state.split_strategy = split_strategy
        state.train_rows = len(X_train)
        state.test_rows = len(X_test)
        if effective_use_time and time_col:
            state.time_column = time_col

        # 3. Analyst (training data summary statistics ONLY)
        self.analyst.run(state, X_train=X_train, y_train=y_train)
        notify()

        # 4. Cleaner (decides Pipeline strategy from training profile ONLY)
        self.cleaner.run(state)
        notify()

        # 5. Feature -> Modeller -> Auditor loop (max 2 retries on newly found leakage)
        fitted_pipeline: Pipeline | None = None
        for attempt in range(self.max_retries + 1):
            features, _ = self.feature.run(state, X_train=X_train)
            notify()

            fitted_pipeline = self.modeller.run(
                state,
                X_train_features=X_train[features],
                y_train=y_train,
            )
            notify()

            newly_blocked = self.auditor.run(
                state,
                X_train_full=X_train,
                y_train=y_train,
            )
            notify()

            if newly_blocked and attempt < self.max_retries:
                for col in newly_blocked:
                    if col not in state.blocked:
                        state.blocked.append(col)
                state.retry_count += 1
                state.log(
                    agent="Orchestrator",
                    decision=f"Retrying from Feature agent (retry {state.retry_count}/{self.max_retries}).",
                    reason=f"Blocked newly detected leakage column(s): {', '.join(newly_blocked)}.",
                )
                notify()
                continue
            if newly_blocked and attempt >= self.max_retries:
                state.warnings.append(
                    f"Reached max leakage retries ({self.max_retries}). Flagged column(s) still present: "
                    f"{', '.join(newly_blocked)}."
                )
            break

        assert fitted_pipeline is not None

        # 6. Single holdout test evaluation — ONCE, at the end
        active_dates = [c for c in state.date_columns if c in state.features]
        active_num_text = [c for c in state.numeric_text_columns if c in state.features]
        active_multilabel = [c for c in state.multilabel_columns if c in state.features]
        active_geo = (
            list(state.geo_columns)
            if len(state.geo_columns) == 2 and all(c in state.features for c in state.geo_columns)
            else []
        )
        test_score, baseline_test_score = evaluate_once_on_test(
            fitted_pipeline=fitted_pipeline,
            X_train=X_train[state.features],
            y_train=y_train,
            X_test=X_test[state.features],
            y_test=y_test,
            task=state.task or "binary",
            cleaning_plan=state.cleaning_plan,
            numeric_text_cols=active_num_text,
            date_cols=active_dates,
            multilabel_cols=active_multilabel,
            geo_cols=active_geo,
            random_state=self.random_state,
        )
        state.test_score = test_score
        state.baseline_test_score = baseline_test_score
        state.log(
            agent="Orchestrator",
            decision=(
                f"Final holdout test {state.metric_name}: {test_score:.4f} "
                f"(baseline {baseline_test_score:.4f})."
            ),
            reason="Test set was held out untouched until all agent decisions and leakage audits finished.",
        )
        notify()

        # 7. Capture input schema from training data ONLY (for safe new-data validation & forms)
        state.input_schema = build_input_schema(
            X_train=X_train,
            features=state.features,
            numeric_text_cols=active_num_text,
            date_cols=active_dates,
        )

        # 8. Reporter
        self.reporter.run(state)
        notify()

        return RunArtifact(
            state=state,
            pipeline=fitted_pipeline,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
