"""Modeller agent: chooses candidate models and runs CV selection on training data only."""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from agents.base import Agent
from core.pipeline import (
    available_models,
    extract_feature_importances,
    get_metric_config,
    train_and_select_models,
)
from core.schemas import ModellerDecision, RunState


class ModellerAgent(Agent):
    name = "Modeller"

    def run(
        self,
        state: RunState,
        X_train_features: pd.DataFrame,
        y_train: pd.Series,
    ) -> Pipeline:
        assert state.task is not None
        catalog = available_models(state.task)
        valid_keys = list(catalog.keys())

        chosen_models = list(valid_keys)
        reason = "Rule-based fallback: trying all candidate models."

        llm_decision = self.ask_llm(
            state,
            system_prompt=(
                "Select which model keys to cross-validate on the training set. "
                "Always include 'baseline' and at least two other model keys from the allowed list."
            ),
            payload={
                "task": state.task,
                "n_train_rows": len(X_train_features),
                "n_features": X_train_features.shape[1],
                "split_strategy": state.split_strategy,
                "allowed_models": catalog,
            },
            schema=ModellerDecision,
        )

        if llm_decision is not None and llm_decision.models:
            validated = [m for m in llm_decision.models if m in catalog]
            unknown = [m for m in llm_decision.models if m not in catalog]
            if unknown:
                state.warnings.append(
                    f"Modeller: Ignored unknown model name(s) from LLM: {', '.join(unknown[:5])}."
                )
                state.used_llm[self.name] = False
            if "baseline" not in validated:
                validated.insert(0, "baseline")
            if len(validated) >= 2:
                chosen_models = list(dict.fromkeys(validated))
                reason = llm_decision.reason or f"LLM selected models: {', '.join(chosen_models)}."
            else:
                reason = "LLM did not return valid model keys; falling back to all candidate models."

        _, metric_name, higher_is_better = get_metric_config(state.task)
        state.metric_name = metric_name
        state.metric_higher_is_better = higher_is_better

        active_dates = [c for c in state.date_columns if c in X_train_features.columns]
        active_num_text = [c for c in state.numeric_text_columns if c in X_train_features.columns]
        active_multilabel = [c for c in state.multilabel_columns if c in X_train_features.columns]
        active_geo = (
            list(state.geo_columns)
            if len(state.geo_columns) == 2 and all(c in X_train_features.columns for c in state.geo_columns)
            else []
        )

        fitted_pipe, best_key, best_params, cv_results, baseline_cv = train_and_select_models(
            X_train=X_train_features,
            y_train=y_train,
            task=state.task,
            cleaning_plan=state.cleaning_plan,
            split_strategy=state.split_strategy,
            model_keys=chosen_models,
            numeric_text_cols=active_num_text,
            date_cols=active_dates,
            multilabel_cols=active_multilabel,
            geo_cols=active_geo,
            random_state=state.random_state,
            n_iter_search=4,
        )

        state.cv_results = cv_results
        state.best_model = best_key
        state.best_model_params = best_params
        state.baseline_score = round(float(baseline_cv), 5)
        state.feature_importances = extract_feature_importances(
            fitted_pipe,
            list(X_train_features.columns),
            X_train=X_train_features,
            y_train=y_train,
            task=state.task,
            random_state=state.random_state,
        )
        state.feature_importance_method = (
            state.feature_importances[0].get("method", "model_native")
            if state.feature_importances
            else ""
        )

        best_cv = max(
            (r for r in cv_results if not r.is_baseline),
            key=lambda r: r.cv_score if higher_is_better else -r.cv_score,
        )
        self.log(
            state,
            decision=(
                f"Best CV model: '{best_cv.model_name}' ({metric_name} = {best_cv.cv_score:.4f} "
                f"vs baseline {baseline_cv:.4f})."
            ),
            reason=f"{reason} Evaluated with {state.split_strategy} CV on training data only.",
        )
        return fitted_pipe
