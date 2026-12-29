"""UI tests for the 'Try with sample data' feature in app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_sample_data_button_loads_persists_and_does_not_autorun():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Button shown when nothing is uploaded
    sample_btns = [b for b in at.button if b.label == "No dataset? Try with sample data"]
    assert len(sample_btns) == 1

    # Click button -> loads sample, fills problem text, shows note, does NOT autorun
    sample_btns[0].click().run()
    assert not at.exception
    assert at.session_state["use_sample_data"] is True
    assert at.session_state["problem_text"] == "Predict which customers will churn"
    assert "run_artifact" not in at.session_state

    assert any("churn_with_leak.csv" in s.value for s in at.success)
    assert any(
        "Sample: which customers will leave? One column in this data secretly gives away the answer. Run it and check the Leakage Audit tab."
        in info.value
        for info in at.info
    )
    # Persists across reruns
    at.run()
    assert not at.exception
    assert at.session_state["use_sample_data"] is True
    assert at.session_state["problem_text"] == "Predict which customers will churn"
    assert any("churn_with_leak.csv" in s.value for s in at.success)
