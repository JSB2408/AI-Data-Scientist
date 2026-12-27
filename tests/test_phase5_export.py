"""Phase 5 tests: report generation, joblib serialization, standalone script score reproduction, overrides."""

from __future__ import annotations

import io
import re
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from agents.llm import LLMClient
from core.export import (
    export_markdown_report,
    generate_training_script,
    serialize_model_joblib,
)
from core.schemas import UserOverrides
from orchestrator import Orchestrator


def _make_dataset(n: int = 200, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(5, 2, n)
    cat = rng.choice(["a", "b", "c", "tiny"], n, p=[0.4, 0.35, 0.23, 0.02])
    prob = 1.0 / (1.0 + np.exp(-(1.6 * x1 - 0.8 * x2 + 4.0 + np.where(cat == "a", 0.6, -0.4))))
    y = (rng.uniform(0, 1, n) < prob).astype(int)
    return pd.DataFrame(
        {
            "customer_id": [f"ID_{i}" for i in range(n)],
            "score_a": np.round(x1, 4),
            "score_b": np.round(x2, 4),
            "group": cat,
            "price_text": [f"${v:,.2f}" for v in np.abs(x1) * 50 + 20],
            "leak_flag": np.where(y == 1, "yes", "no"),
            "churn": y,
        }
    )


def test_exported_script_reproduces_exact_score(tmp_path: Path):
    df = _make_dataset()
    csv_path = tmp_path / "churn_sample.csv"
    df.to_csv(csv_path, index=False)

    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    artifact = orch.run(df, problem="Predict churn", dataset_name=csv_path.name)
    st = artifact.state

    # Model joblib roundtrip
    model_bytes = serialize_model_joblib(artifact.pipeline)
    loaded_pipe = joblib.load(io.BytesIO(model_bytes))
    preds_orig = artifact.pipeline.predict(artifact.X_test[st.features])
    preds_loaded = loaded_pipe.predict(artifact.X_test[st.features])
    assert np.array_equal(preds_orig, preds_loaded)

    # Markdown report
    report_md = export_markdown_report(st)
    assert "# AI Data Scientist — Run Report" in report_md
    assert "Leakage & Overfitting Audit" in report_md
    assert "Model Card" in report_md
    assert str(st.target) in report_md

    # Standalone script execution reproduces exact holdout test score
    script_code = generate_training_script(
        st, artifact.X_train, default_data_path=str(csv_path)
    )
    script_path = tmp_path / "train_model.py"
    script_path.write_text(script_code, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(script_path), str(csv_path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    m_test = re.search(r"TEST_SCORE=([0-9.\-]+)", proc.stdout)
    m_base = re.search(r"BASELINE_SCORE=([0-9.\-]+)", proc.stdout)
    assert m_test and m_base, f"Unexpected script output:\n{proc.stdout}\n{proc.stderr}"
    reproduced_test = float(m_test.group(1))
    reproduced_base = float(m_base.group(1))
    assert abs(reproduced_test - st.test_score) < 1e-4
    assert abs(reproduced_base - st.baseline_test_score) < 1e-4
    assert (tmp_path / "model.joblib").exists()


def test_user_overrides_drop_and_keep_columns():
    df = _make_dataset(n=160)
    overrides = UserOverrides(drop_columns=["score_b"], keep_columns=["leak_flag"])
    orch = Orchestrator(llm=LLMClient(api_key="", model=""))
    artifact = orch.run(
        df, problem="Predict churn", dataset_name="churn.csv", overrides=overrides
    )
    st = artifact.state
    assert "score_b" in st.dropped
    assert "score_b" not in st.features
    assert "leak_flag" in st.features
    assert "leak_flag" not in st.blocked
