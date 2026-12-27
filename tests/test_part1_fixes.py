"""Regression tests for all Part 1 real-world fixes discovered on the Zomato dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.framer import FramerAgent, _match_target_from_problem
from core.audit import run_leakage_audit
from core.charts import (
    confusion_matrix_chart,
    cv_leaderboard_chart,
    driver_direction_chart,
    feature_importance_chart,
)
from core.data import (
    DataValidationError,
    derive_binary_target,
    detect_geo_columns,
    detect_mixed_currency_warnings,
    detect_multilabel_columns,
    detect_post_outcome_columns,
)
from core.pipeline import GeoDensityTransformer, MultiLabelTagEncoder
from core.schemas import CVResult, RunState, UserOverrides
from orchestrator import Orchestrator


def _make_zomato_like_df(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    country = rng.choice([1, 162], size=n, p=[0.7, 0.3])
    currency = np.where(country == 1, "INR", "Botswana Pula(P)")
    # Different cost scales per country -> Price range depends on Cost + Country!
    price_range = rng.choice([1, 2, 3, 4], size=n, p=[0.4, 0.3, 0.2, 0.1])
    cost = np.where(
        country == 1,
        price_range * 350 + rng.normal(0, 25, n),
        price_range * 900 + rng.normal(0, 50, n),
    ).clip(100, 6000)
    cuisines = rng.choice(
        ["Italian, Pizza", "Japanese, Sushi", "Indian, Chinese", "Cafe, Desserts", "Filipino, Asian"],
        size=n,
    )
    lat = rng.normal(14.56, 0.04, n)
    lon = rng.normal(121.02, 0.04, n)
    rated_prob = 1.0 / (1.0 + np.exp(-(price_range - 2.0 + rng.normal(0, 0.6, n))))
    is_rated = rng.uniform(0, 1, n) < rated_prob
    agg_rating = np.where(is_rated, np.round(rng.uniform(2.5, 4.9, n), 1), 0.0)
    votes = np.where(is_rated, rng.integers(10, 800, n), 0)
    rating_color = np.where(agg_rating >= 4.5, "Dark Green", np.where(agg_rating >= 3.5, "Green", "White"))
    rating_text = np.where(agg_rating >= 4.5, "Excellent", np.where(agg_rating >= 3.5, "Good", "Not rated"))
    return pd.DataFrame(
        {
            "Restaurant ID": np.arange(10000, 10000 + n),
            "Country Code": country,
            "Currency": currency,
            "Longitude": lon,
            "Latitude": lat,
            "Cuisines": cuisines,
            "Average Cost for two": np.round(cost, 0),
            "Price range": price_range,
            "Switch to order menu": ["No"] * n,
            "Has Table booking": rng.choice(["Yes", "No"], n),
            "Has Online delivery": rng.choice(["Yes", "No"], n),
            "Aggregate rating": agg_rating,
            "Rating color": rating_color,
            "Rating text": rating_text,
            "Votes": votes,
        }
    )


def test_framer_does_not_pick_input_column_from_given_clause():
    df = _make_zomato_like_df(120)
    problem = (
        "A founder wants to open a restaurant. Given its location, cuisines, cost for two, "
        "price range, table booking, online delivery and nearby competition, predict: "
        "Will it attract enough customers to get a Zomato rating at all? "
        "If it gets rated, will it score 3.5 or higher?"
    )
    assert _match_target_from_problem(problem, list(df.columns)) is None

    framer = FramerAgent(llm=None)
    state = RunState(problem=problem)
    with pytest.raises(DataValidationError, match="derived|target"):
        framer.run(state, df)


def test_derive_binary_target_and_stage2_filter():
    df = _make_zomato_like_df(180)
    stage1 = derive_binary_target(
        df, source_col="Aggregate rating", operator=">", threshold=0.0,
        new_target_name="is_rated", drop_source_cols=["Aggregate rating", "Rating color", "Rating text", "Votes"]
    )
    assert "is_rated" in stage1.columns
    assert set(stage1["is_rated"].unique()).issubset({0, 1})
    assert "Aggregate rating" not in stage1.columns
    assert "Votes" not in stage1.columns

    stage2 = derive_binary_target(
        df, source_col="Aggregate rating", operator=">=", threshold=3.5,
        new_target_name="high_rating", filter_col="Aggregate rating", filter_gt=0.0,
        drop_source_cols=["Aggregate rating", "Rating color", "Rating text", "Votes"]
    )
    assert len(stage2) < len(stage1)
    assert "high_rating" in stage2.columns


def test_detectors_find_multilabel_geo_currency_and_post_outcome():
    df = _make_zomato_like_df(120)
    assert "Cuisines" in detect_multilabel_columns(df)
    assert detect_geo_columns(df) == ["Latitude", "Longitude"]
    assert len(detect_mixed_currency_warnings(df)) >= 1
    post = detect_post_outcome_columns(list(df.columns))
    for col in ("Votes", "Aggregate rating", "Rating color", "Rating text"):
        assert col in post


def test_multilabel_and_geo_transformers():
    df = _make_zomato_like_df(80)
    ml = MultiLabelTagEncoder(max_tags=5)
    mat_ml = ml.fit_transform(df[["Cuisines"]])
    assert mat_ml.shape == (80, 6)  # count + 5 top tags

    geo = GeoDensityTransformer()
    mat_geo = geo.fit_transform(df[["Latitude", "Longitude"]])
    assert mat_geo.shape == (80, 3)
    assert np.isfinite(mat_geo).all()


def test_audit_catches_pairwise_leak_dropped_ids_and_near_threshold_overfit():
    df = _make_zomato_like_df(220)
    y = df["Price range"].astype(str)
    X = df.drop(columns=["Price range"])
    cv_results = [
        CVResult(
            model_name="random_forest", cv_score=0.8455, cv_std=0.007, train_score=0.9967,
            metric_name="Macro F1", higher_is_better=True,
        ),
        CVResult(
            model_name="gradient_boosting", cv_score=0.8797, cv_std=0.013, train_score=0.9938,
            metric_name="Macro F1", higher_is_better=True,
        ),
    ]
    findings, _ = run_leakage_audit(
        X, y, task="multiclass", cv_results=cv_results,
        already_dropped={"Restaurant ID", "Switch to order menu"},
    )
    checks = {f.check for f in findings}
    assert "ID-like column" in checks
    assert "Possible post-outcome feature" in checks
    assert "Mixed currency / scale" in checks
    assert "Pairwise composite leakage" in checks
    overfit_findings = [f for f in findings if f.check == "Overfitting gap"]
    assert len(overfit_findings) == 2
    assert any(f.severity == "high" and "random_forest" in f.evidence for f in overfit_findings)
    assert any(f.severity == "medium" and "gradient_boosting" in f.evidence for f in overfit_findings)


def test_orchestrator_surfaces_dropped_columns_in_audit_and_builds_insight_cards():
    df = _make_zomato_like_df(200)
    df_s1 = derive_binary_target(
        df, source_col="Aggregate rating", operator=">", threshold=0.0,
        new_target_name="is_rated",
        drop_source_cols=["Aggregate rating", "Rating color", "Rating text", "Votes"],
    )
    orch = Orchestrator()
    artifact = orch.run(
        df_s1,
        problem="Predict whether a restaurant gets rated.",
        dataset_name="zomato_test.csv",
        selected_target="is_rated",
        overrides=UserOverrides(drop_columns=["Restaurant ID"]),
    )
    st = artifact.state
    # Audit MUST NOT be empty — dropped constant & ID columns must be visible!
    assert len(st.audit_findings) >= 2
    audited_cols = {f.column for f in st.audit_findings}
    assert "Switch to order menu" in audited_cols
    assert "Restaurant ID" in audited_cols
    assert len(st.insight_cards) >= 2
    assert "Cuisines" in st.multilabel_columns
    assert st.geo_columns == ["Latitude", "Longitude"]

    # Interactive Altair charts build cleanly
    assert cv_leaderboard_chart(st) is not None
    assert feature_importance_chart(st) is not None
    assert driver_direction_chart(artifact.X_train, artifact.y_train, st, "Price range") is not None
    assert confusion_matrix_chart(np.array([[20, 5], [4, 15]]), ["0", "1"]) is not None
