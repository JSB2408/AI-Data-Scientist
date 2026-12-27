"""Phase 6 end-to-end tests covering all Section 8 requirements and Streamlit AppTest smoke run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agents.llm import LLMClient
from core.data import DataValidationError, load_table
from orchestrator import Orchestrator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_sample_churn_with_leak_removes_leak_and_beats_baseline():
    df = load_table(DATA_DIR / "churn_with_leak.csv")
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    artifact = orch.run(df, problem="Predict customer churn.", dataset_name="churn_with_leak.csv")
    st = artifact.state
    assert st.task == "binary"
    assert "churn_status_after_cancel" in st.blocked
    assert "churn_status_after_cancel" not in st.features
    assert "customer_id" in st.dropped
    assert st.test_score > st.baseline_test_score


def test_sample_regression_with_date_column_time_split():
    df = load_table(DATA_DIR / "housing_time_regression.csv")
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    artifact = orch.run(
        df,
        problem="Predict sale_price for incoming listings.",
        dataset_name="housing_time_regression.csv",
        selected_time_column="listing_date",
        use_time_split=True,
    )
    st = artifact.state
    assert st.task == "regression"
    assert st.split_strategy == "time"
    assert st.test_score < st.baseline_test_score


def test_sample_multiclass_messy_handles_text_numbers_empty_and_heavy_missing():
    df = load_table(DATA_DIR / "multiclass_messy.csv")
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    artifact = orch.run(
        df,
        problem="Classify customer tier into gold, silver, or bronze.",
        dataset_name="multiclass_messy.csv",
        selected_target="tier",
    )
    st = artifact.state
    assert st.task == "multiclass"
    assert len(st.classes) == 3
    assert "empty_col" in st.dropped
    assert "heavy_missing_col" in st.dropped
    assert "spend_text" in st.numeric_text_columns
    assert st.test_score > st.baseline_test_score


def test_streamlit_app_starts_without_exception():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert "AI Data Scientist" in at.title[0].value
