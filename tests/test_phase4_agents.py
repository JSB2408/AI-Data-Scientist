"""Phase 4 tests: seven agents, orchestrator leakage retry loop, fallback and broken/adversarial LLM."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.llm import LLMClient
from orchestrator import Orchestrator


class FakeBrokenLLM(LLMClient):
    """Simulates an LLM returning invalid JSON, unknown columns, and unknown models."""

    def __init__(self, mode: str = "bad_json") -> None:
        super().__init__(api_key="fake-key-for-test", model="fake-model")
        self.mode = mode
        self.seen_payloads: list[dict] = []

    def generate_raw_text(self, system_prompt: str, user_payload: dict, response_model):
        self.seen_payloads.append(user_payload)
        if self.mode == "bad_json":
            return "{not valid json!!!"
        if self.mode == "unknown_refs":
            name = response_model.__name__
            if name == "FramerDecision":
                return '{"target": "nonexistent_target", "task": "binary", "reason": "hallucinated"}'
            if name == "FeatureDecision":
                return '{"exclude_columns": ["ghost_col", "fake_id"], "reason": "hallucinated"}'
            if name == "ModellerDecision":
                return '{"models": ["super_mega_nn_9000"], "reason": "hallucinated"}'
            if name == "AnalystDecision":
                return '{"insights": ["Insight 1", "Insight 2"], "reason": "ok"}'
            if name == "CleanerDecision":
                return '{"numeric_impute": "median", "categorical_impute": "missing", "outlier_strategy": "none", "rare_category_min_freq": 0.02, "extract_date_parts": true, "repair_numeric_text": true, "reason": "ok"}'
            if name == "ReporterDecision":
                return '{"summary": "Completed run.", "recommendations": ["Check leaks"], "reason": "ok"}'
        if self.mode == "raise":
            raise RuntimeError("API timeout")
        return "{}"


def _make_churn_with_leak(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(70, 20, n).clip(20, 150)
    tickets = rng.poisson(2, n)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.5, 0.3, 0.2])
    logit = -1.2 + 0.03 * (monthly - 70) - 0.04 * tenure + 0.4 * tickets + np.where(contract == "month-to-month", 0.9, -0.5)
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, n) < prob).astype(int)
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "tenure": tenure,
            "monthly_charges": np.round(monthly, 2),
            "support_tickets": tickets,
            "contract": contract,
            "churn_status_after_cancel": np.where(churn == 1, "cancelled", "active"),  # planted leak!
            "empty_notes": [None] * n,
            "constant_region": ["US"] * n,
            "churn": churn,
        }
    )
    # Add exact duplicate rows
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)
    return df


def test_orchestrator_without_api_key_catches_and_removes_planted_leak():
    df = _make_churn_with_leak()
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    updates = []
    artifact = orch.run(
        df,
        problem="Predict customer churn before renewal.",
        dataset_name="churn.csv",
        on_update=lambda s: updates.append(len(s.decision_log)),
    )
    st = artifact.state
    assert st.target == "churn"
    assert st.task == "binary"
    assert st.duplicates == 5
    assert "customer_id" in st.dropped
    assert "empty_notes" in st.dropped
    assert "constant_region" in st.dropped
    assert "churn_status_after_cancel" in st.blocked
    assert "churn_status_after_cancel" in st.dropped
    assert "churn_status_after_cancel" not in st.features
    assert st.retry_count >= 1
    assert st.test_score is not None
    assert st.baseline_test_score is not None
    assert st.test_score > st.baseline_test_score
    assert st.summary
    assert len(st.decision_log) >= 7
    assert len(updates) >= 7


def test_orchestrator_survives_broken_invalid_json_llm():
    df = _make_churn_with_leak(n=150)
    fake = FakeBrokenLLM(mode="bad_json")
    orch = Orchestrator(llm=fake)
    artifact = orch.run(df, problem="Predict churn.", dataset_name="churn.csv")
    st = artifact.state
    assert st.target == "churn"
    assert st.test_score is not None
    assert "churn_status_after_cancel" in st.blocked
    assert any("invalid structured output" in w.lower() for w in st.warnings)
    # Verify NO raw rows were ever sent to the fake LLM
    for payload in fake.seen_payloads:
        for forbidden in ("rows", "raw_rows", "sample_rows", "records", "head", "data"):
            assert forbidden not in payload


def test_orchestrator_survives_unknown_columns_and_models_from_llm():
    df = _make_churn_with_leak(n=150)
    fake = FakeBrokenLLM(mode="unknown_refs")
    orch = Orchestrator(llm=fake)
    artifact = orch.run(df, problem="Predict churn.", dataset_name="churn.csv")
    st = artifact.state
    assert st.target == "churn"
    assert "ghost_col" not in st.dropped
    assert st.best_model in {"logistic_regression", "random_forest", "gradient_boosting"}
    assert any("unknown" in w.lower() for w in st.warnings)


def test_test_set_never_passed_to_modeller_or_auditor(monkeypatch):
    """Verify strictly that X_test / y_test are untouched during model selection and audit."""
    import orchestrator as orch_mod

    df = _make_churn_with_leak(n=140)
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    seen_ids: dict[str, set] = {}

    orig_modeller_run = orch.modeller.run
    orig_auditor_run = orch.auditor.run
    orig_eval = orch_mod.evaluate_once_on_test
    eval_calls = {"count": 0}

    def wrapped_modeller(state, X_train_features, y_train):
        seen_ids["modeller"] = set(X_train_features.index)
        return orig_modeller_run(state, X_train_features, y_train)

    def wrapped_auditor(state, X_train_full, y_train):
        seen_ids["auditor"] = set(X_train_full.index)
        return orig_auditor_run(state, X_train_full, y_train)

    def wrapped_eval(*args, **kwargs):
        eval_calls["count"] += 1
        return orig_eval(*args, **kwargs)

    orch.modeller.run = wrapped_modeller
    orch.auditor.run = wrapped_auditor
    monkeypatch.setattr(orch_mod, "evaluate_once_on_test", wrapped_eval)

    artifact = orch.run(df, problem="Predict churn.", dataset_name="churn.csv")
    test_idx = set(artifact.X_test.index)
    assert eval_calls["count"] == 1
    assert seen_ids["modeller"].isdisjoint(test_idx)
    assert seen_ids["auditor"].isdisjoint(test_idx)
