"""Phase 1 tests: file loading, validation, profiling, and clear error messages."""

from __future__ import annotations

import io
import pandas as pd
import pytest

from core.data import (
    DataValidationError,
    detect_date_columns,
    detect_numeric_text_columns,
    load_table,
    prepare_target_and_dedupe,
    profile_dataframe,
)


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    return buf.getvalue()


def test_load_csv_and_excel():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    loaded_csv = load_table(_to_csv_bytes(df), filename="sample.csv")
    loaded_xlsx = load_table(_to_excel_bytes(df), filename="sample.xlsx")
    assert list(loaded_csv.columns) == ["a", "b"]
    assert len(loaded_csv) == 3
    assert list(loaded_xlsx.columns) == ["a", "b"]
    assert len(loaded_xlsx) == 3


def test_bad_files_raise_clear_errors():
    with pytest.raises(DataValidationError, match="empty"):
        load_table(b"", filename="empty.csv")

    with pytest.raises(DataValidationError, match="Unsupported file type"):
        load_table(b"abc", filename="notes.txt")

    with pytest.raises(DataValidationError, match="Excel"):
        load_table(b"not an excel file", filename="bad.xlsx")

    with pytest.raises(DataValidationError, match="Duplicate column names"):
        load_table(b"a,b,a\n1,2,3\n4,5,6\n", filename="dups.csv")


def test_duplicate_excel_columns_caught():
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["id", "score", "score"])
    ws.append([1, 10, 20])
    buf = io.BytesIO()
    wb.save(buf)

    with pytest.raises(DataValidationError, match="Duplicate column names"):
        load_table(buf.getvalue(), filename="dup.xlsx")


def test_target_validation_errors():
    # One-value target
    df_one = pd.DataFrame({"x": range(60), "y": ["yes"] * 60})
    with pytest.raises(DataValidationError, match="only one unique value"):
        prepare_target_and_dedupe(df_one, "y")

    # Under 50 rows
    df_small = pd.DataFrame({"x": range(30), "y": [0, 1] * 15})
    with pytest.raises(DataValidationError, match="At least 50 rows"):
        prepare_target_and_dedupe(df_small, "y")

    # Class with under 5 rows
    df_rare = pd.DataFrame({"x": range(60), "y": ["a"] * 57 + ["b"] * 3})
    with pytest.raises(DataValidationError, match="at least 5 rows"):
        prepare_target_and_dedupe(df_rare, "y")


def test_detect_numeric_text_and_dates_and_profile():
    df = pd.DataFrame(
        {
            "price": ["$1,200.50", "$850.00", "$99.95", "$420.10", "$300.00", "$150.00"],
            "event_date": pd.date_range("2025-01-01", periods=6).strftime("%Y-%m-%d"),
            "empty_col": [None] * 6,
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    assert "price" in detect_numeric_text_columns(df, exclude={"target"})
    assert "event_date" in detect_date_columns(df, exclude={"target"})
    prof = profile_dataframe(df, target="target", task="binary")
    assert prof["n_rows"] == 6
    assert "empty_col" in prof["empty_columns"]
    assert "price" in prof["numeric_text_columns"]
    assert "event_date" in prof["date_columns"]
