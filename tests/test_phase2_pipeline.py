"""Phase 2 tests: core data splitting, preprocessing pipeline, CV model selection, single test eval."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.data import (
    detect_date_columns,
    detect_numeric_text_columns,
    prepare_target_and_dedupe,
    split_train_test,
)
from core.pipeline import evaluate_once_on_test, train_and_select_models
from core.schemas import CleaningPlan


def _make_binary_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    cat = rng.choice(["north", "south", "east", "west", "tiny"], size=n, p=[0.3, 0.3, 0.2, 0.18, 0.02])
    logit = 1.8 * x1 - 1.2 * x2 + np.where(cat == "north", 0.8, -0.3)
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(0, 1, n) < prob).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "region": cat, "target": y})
    df.loc[rng.choice(n, 20, replace=False), "x1"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "region"] = None
    return df


def _make_regression_df(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    x1 = rng.normal(10, 3, n)
    x2 = rng.uniform(0, 50, n)
    noise = rng.normal(0, 2.0, n)
    trend = np.linspace(0, 20, n)
    y = 5.0 + 3.2 * x1 - 0.7 * x2 + trend + noise
    return pd.DataFrame(
        {
            "order_date": dates.strftime("%Y-%m-%d"),
            "price_text": [f"${v:,.2f}" for v in x1],
            "volume": x2,
            "target": y,
        }
    )


def _make_multiclass_df(n: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = np.where(x1 + x2 > 0.7, "high", np.where(x1 + x2 < -0.7, "low", "mid"))
    price = [f"${v:,.2f}" if i % 5 != 0 else None for i, v in enumerate(np.abs(x1) * 100 + 10)]
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "price_str": price,
            "segment": y,
        }
    )


def test_binary_classification_beats_baseline():
    df = _make_binary_df()
    cleaned, task, classes, _, _ = prepare_target_and_dedupe(df, "target")
    assert task == "binary"
    assert len(classes) == 2

    X_train, X_test, y_train, y_test, strategy = split_train_test(cleaned, "target", task)
    assert strategy == "stratified"

    plan = CleaningPlan()
    pipe, best_key, _, cv_results, baseline_cv = train_and_select_models(
        X_train, y_train, task, plan, split_strategy=strategy, n_iter_search=3
    )
    assert best_key != "baseline"
    assert len(cv_results) >= 4
    test_score, baseline_test = evaluate_once_on_test(
        pipe, X_train, y_train, X_test, y_test, task, plan
    )
    assert test_score > baseline_test + 0.15
    assert baseline_cv >= 0.4


def test_regression_with_time_split_beats_baseline():
    df = _make_regression_df()
    cleaned, task, _, _, _ = prepare_target_and_dedupe(df, "target")
    assert task == "regression"

    num_text = detect_numeric_text_columns(cleaned, exclude={"target"})
    dates = detect_date_columns(cleaned, exclude={"target"})
    assert "price_text" in num_text
    assert "order_date" in dates

    X_train, X_test, y_train, y_test, strategy = split_train_test(
        cleaned, "target", task, time_column="order_date", use_time_split=True
    )
    assert strategy == "time"
    # Verify chronological order: max train date <= min test date
    assert pd.to_datetime(X_train["order_date"]).max() <= pd.to_datetime(X_test["order_date"]).min()

    plan = CleaningPlan()
    pipe, best_key, _, _, _ = train_and_select_models(
        X_train,
        y_train,
        task,
        plan,
        split_strategy=strategy,
        numeric_text_cols=num_text,
        date_cols=dates,
        n_iter_search=3,
    )
    assert best_key != "baseline"
    test_mae, baseline_mae = evaluate_once_on_test(
        pipe,
        X_train,
        y_train,
        X_test,
        y_test,
        task,
        plan,
        numeric_text_cols=num_text,
        date_cols=dates,
    )
    assert test_mae < baseline_mae * 0.6


def test_multiclass_with_numeric_as_text_and_missing():
    df = _make_multiclass_df()
    cleaned, task, classes, _, _ = prepare_target_and_dedupe(df, "segment")
    assert task == "multiclass"
    assert sorted(classes) == ["high", "low", "mid"]

    num_text = detect_numeric_text_columns(cleaned, exclude={"segment"})
    assert "price_str" in num_text

    X_train, X_test, y_train, y_test, strategy = split_train_test(cleaned, "segment", task)
    plan = CleaningPlan()
    pipe, best_key, _, _, _ = train_and_select_models(
        X_train, y_train, task, plan, split_strategy=strategy, numeric_text_cols=num_text, n_iter_search=3
    )
    test_f1, baseline_f1 = evaluate_once_on_test(
        pipe, X_train, y_train, X_test, y_test, task, plan, numeric_text_cols=num_text
    )
    assert best_key != "baseline"
    assert test_f1 > baseline_f1 + 0.3
