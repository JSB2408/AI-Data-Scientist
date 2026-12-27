"""Tests for post-selection quick wins: permutation importance, diagnostics, error slices, prediction tab."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agents.llm import LLMClient
from core.data import DataValidationError, load_table
from core.diagnostics import (
    build_diagnostics_insights,
    compute_binary_oof_proba,
    compute_error_slices,
    compute_multiclass_metrics,
    compute_regression_metrics,
    compute_threshold_metrics,
    find_optimal_thresholds,
    get_binary_classes_and_proba,
    make_confusion_matrix_figure,
    make_error_slices_figure,
    make_prediction_output_figure,
    make_regression_diagnostics_figure,
    make_roc_pr_curves_figure,
    make_threshold_tradeoff_figure,
)
from core.pipeline import build_pipeline, extract_feature_importances
from core.predict import build_input_schema, predict_dataframe, validate_scoring_dataframe
from core.schemas import CleaningPlan
from orchestrator import Orchestrator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_permutation_importance_works_for_hist_gradient_boosting():
    rng = np.random.default_rng(42)
    n = 180
    signal = rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    y = pd.Series((signal * 2.5 + rng.normal(0, 0.5, n) > 0).astype(str))
    X = pd.DataFrame({"strong_signal": signal, "pure_noise": noise})

    pipe = build_pipeline(
        X, CleaningPlan(), model_key="gradient_boosting", task="binary", random_state=42
    )
    pipe.fit(X, y)

    imps = extract_feature_importances(
        pipe, list(X.columns), X_train=X, y_train=y, task="binary", random_state=42
    )
    assert len(imps) == 2
    assert imps[0]["method"] == "permutation_training"
    assert imps[0]["feature"] == "strong_signal"
    assert imps[0]["importance"] > imps[1]["importance"]
    assert abs(sum(i["importance"] for i in imps) - 1.0) < 0.01


def test_binary_diagnostics_oof_threshold_and_figures():
    df = load_table(DATA_DIR / "churn_with_leak.csv")
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    artifact = orch.run(df, problem="Predict churn", dataset_name="churn_with_leak.csv")
    st = artifact.state

    # Check permutation importance or native importance is populated
    assert len(st.feature_importances) > 0
    assert st.feature_importance_method in {"model_native", "permutation_training"}

    oof = compute_binary_oof_proba(
        artifact.pipeline, artifact.X_train[st.features], artifact.y_train,
        split_strategy=st.split_strategy, random_state=st.random_state,
    )
    assert oof is not None
    classes, pos_label, oof_proba, oof_y = oof
    assert len(oof_proba) == len(oof_y)

    recs = find_optimal_thresholds(oof_y, oof_proba, pos_label, fp_cost=1.0, fn_cost=5.0)
    assert 0.05 <= recs["f1"]["threshold"] <= 0.95
    assert 0.05 <= recs["min_cost"]["threshold"] <= 0.95
    # With FN cost 5x higher than FP cost, min_cost threshold should be <= F1 threshold or low
    assert recs["min_cost"]["threshold"] <= 0.65

    _, test_pos, test_proba = get_binary_classes_and_proba(artifact.pipeline, artifact.X_test[st.features])
    m = compute_threshold_metrics(artifact.y_test, test_proba, test_pos, threshold=recs["f1"]["threshold"])
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == len(artifact.y_test)

    preds = np.where(test_proba >= recs["f1"]["threshold"], test_pos, classes[0])
    slices_df, overall = compute_error_slices(
        artifact.X_test[st.features], artifact.y_test, preds, task="binary",
        features=st.features, y_proba=test_proba, pos_label=test_pos,
    )
    insights = build_diagnostics_insights(st, m, slices_df, overall, recommended_threshold=recs["f1"]["threshold"])
    assert len(insights) >= 2

    # Ensure every figure renders cleanly
    figs = [
        make_confusion_matrix_figure(np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]), classes),
        make_roc_pr_curves_figure(artifact.y_test, test_proba, test_pos, threshold=0.45),
        make_threshold_tradeoff_figure(oof_y, oof_proba, pos_label, selected_threshold=0.45, fp_cost=1.0, fn_cost=5.0),
    ]
    if not slices_df.empty:
        figs.append(make_error_slices_figure(slices_df, overall, "Error rate"))
    for fig in figs:
        assert fig is not None
        plt.close(fig)


def test_regression_diagnostics_and_worst_slice_detection():
    rng = np.random.default_rng(1)
    n = 120
    group = np.array(["reliable"] * 80 + ["noisy"] * 40)
    y_true = pd.Series(np.linspace(0, 100, n))  # includes 0 to verify safe MAPE
    noise = np.where(group == "noisy", rng.normal(0, 25, n), rng.normal(0, 2, n))
    y_pred = y_true.to_numpy() + noise
    X = pd.DataFrame({"segment": group, "x": np.arange(n)})

    m = compute_regression_metrics(y_true, y_pred)
    assert m["rmse"] >= m["mae"]
    assert m["mape"] is not None
    assert m["r2"] is not None

    slices_df, overall = compute_error_slices(X, y_true, y_pred, task="regression", features=["segment"])
    assert not slices_df.empty
    assert slices_df.iloc[0]["slice"] == "noisy"
    assert slices_df.iloc[0]["ratio_vs_overall"] > 1.5

    fig = make_regression_diagnostics_figure(m)
    assert fig is not None
    plt.close(fig)


def test_multiclass_metrics():
    y_true = pd.Series(["a", "b", "c", "a", "b", "c"])
    y_pred = np.array(["a", "b", "b", "a", "b", "c"])
    m = compute_multiclass_metrics(y_true, y_pred, ["a", "b", "c"])
    assert m["confusion_matrix"].shape == (3, 3)
    assert 0.7 <= m["accuracy"] <= 0.9
    assert len(m["per_class"]) == 3


def test_predict_schema_validation_unseen_categories_and_threshold():
    df = load_table(DATA_DIR / "churn_with_leak.csv")
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    artifact = orch.run(df, problem="Predict churn", dataset_name="churn_with_leak.csv")
    st = artifact.state

    schema = st.input_schema
    assert schema["features"] == st.features

    # Missing required column raises clear DataValidationError
    bad_df = df.drop(columns=[st.features[0]]).head(5)
    with pytest.raises(DataValidationError, match="missing"):
        validate_scoring_dataframe(bad_df, schema)

    # Extra column + unseen category + out-of-range numeric warn cleanly and still predict
    new_df = artifact.X_test[st.features].head(15).copy()
    new_df["bonus_extra_col"] = "ignored"
    if "contract" in new_df.columns:
        new_df.iloc[0, new_df.columns.get_loc("contract")] = "ten-year-mystery"
    if "monthly_charges" in new_df.columns:
        new_df.iloc[0, new_df.columns.get_loc("monthly_charges")] = 9999.0

    scored_low, summary_low, warnings, report = predict_dataframe(
        artifact.pipeline, new_df, state=st, schema=schema, threshold=0.20
    )
    scored_high, summary_high, _, _ = predict_dataframe(
        artifact.pipeline, new_df, state=st, schema=schema, threshold=0.80
    )
    assert len(scored_low) == 15
    assert f"predicted_{st.target}" in scored_low.columns
    assert "confidence" in scored_low.columns
    assert any("extra column" in w.lower() for w in warnings)
    assert any("unseen category" in w.lower() for w in warnings)
    assert any("outside training range" in w.lower() for w in warnings)
    # Lower threshold predicts >= as many positives as higher threshold
    assert summary_low["positive_rate"] >= summary_high["positive_rate"]

    fig = make_prediction_output_figure(scored_low, st, top_feature=st.features[0])
    assert fig is not None
    plt.close(fig)


def test_app_still_starts_cleanly():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
