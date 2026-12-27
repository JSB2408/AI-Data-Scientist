"""Phase 3 tests: leakage audit catches planted leaks, ID columns, duplicates, dates, and overfitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.audit import run_leakage_audit
from core.schemas import CVResult


def test_audit_catches_binary_leak_and_id_columns():
    rng = np.random.default_rng(42)
    n = 200
    x1 = rng.normal(0, 1, n)
    y = pd.Series((x1 + rng.normal(0, 0.7, n) > 0).astype(int).astype(str))
    X = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(n)],
            "record_code": np.arange(1000, 1000 + n),
            "feature_a": x1,
            "churn_copy": y.values,  # exact copy leak
        }
    )

    findings, blocked = run_leakage_audit(
        X, y, task="binary", split_strategy="stratified", duplicates_removed=5
    )
    assert "customer_id" in blocked
    assert "record_code" in blocked
    assert "churn_copy" in blocked
    assert "feature_a" not in blocked

    checks = {f.check for f in findings}
    assert "Duplicate rows" in checks
    assert "ID-like column" in checks
    assert "Single-column leakage" in checks

    for f in findings:
        assert f.evidence
        assert f.action_label
        assert f.override_hint


def test_audit_catches_regression_leak_and_recommends_time_split():
    rng = np.random.default_rng(9)
    n = 180
    dates = pd.date_range("2025-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    x = rng.normal(50, 10, n)
    y = pd.Series(2.0 * x + rng.normal(0, 3.0, n))
    X = pd.DataFrame(
        {
            "sale_date": dates,
            "clean_feature": x,
            "leaked_total": y * 1.01 + rng.normal(0, 0.05, n),
        }
    )

    findings, blocked = run_leakage_audit(
        X, y, task="regression", split_strategy="random"
    )
    assert "leaked_total" in blocked
    assert "sale_date" not in blocked
    assert any(f.check == "Date column detected" and f.action == "recommend_time_split" for f in findings)


def test_audit_catches_multiclass_leak_and_overfitting_gap():
    rng = np.random.default_rng(3)
    n = 180
    x = rng.normal(0, 1, n)
    y = pd.Series(np.where(x > 0.5, "c2", np.where(x < -0.5, "c0", "c1")))
    X = pd.DataFrame({"x": x, "answer_copy": y.values})
    cv_results = [
        CVResult(
            model_name="random_forest",
            cv_score=0.65,
            cv_std=0.04,
            train_score=0.98,
            metric_name="Macro F1",
            higher_is_better=True,
        )
    ]
    findings, blocked = run_leakage_audit(
        X, y, task="multiclass", split_strategy="stratified", cv_results=cv_results, best_model_name="random_forest"
    )
    assert "answer_copy" in blocked
    assert any(f.check == "Overfitting gap" for f in findings)


def test_audit_respects_user_keep_override():
    rng = np.random.default_rng(5)
    n = 120
    x = rng.normal(0, 1, n)
    y = pd.Series((x > 0).astype(str))
    X = pd.DataFrame({"x": x, "leak_col": y.values})

    findings, blocked = run_leakage_audit(
        X, y, task="binary", keep_overrides={"leak_col"}
    )
    assert "leak_col" not in blocked
    assert any(f.column == "leak_col" and f.action == "warn" and not f.blocked for f in findings)
