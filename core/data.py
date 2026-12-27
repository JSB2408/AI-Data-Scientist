"""Data loading, validation, profiling, and splitting utilities."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from core.schemas import SplitStrategy, TaskType

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
DEFAULT_MAX_ROWS = 50_000
MIN_ROWS = 50
MAX_CLASSES = 20
MIN_CLASS_COUNT = 5
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

_NUMERIC_CLEAN_RE = re.compile(r"[,$€£¥%\s]")


class DataValidationError(ValueError):
    """User-facing error raised when uploaded data fails validation."""


def _validate_dataframe_structure(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or len(df.columns) == 0:
        raise DataValidationError(
            "The uploaded file contains no rows or columns. Please upload a non-empty CSV or Excel file."
        )

    raw_cols = [str(c).strip() for c in df.columns]
    if any(c == "" or c.lower().startswith("unnamed:") for c in raw_cols):
        # Allow Unnamed columns only if they have real names, otherwise rename cleanly and warn later.
        # Keep duplicate check on original trimmed names.
        pass

    seen: dict[str, int] = {}
    duplicates: list[str] = []
    for col in raw_cols:
        key = col.lower()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 2:
            duplicates.append(col)
    if duplicates:
        dup_list = ", ".join(f"'{c}'" for c in duplicates[:10])
        raise DataValidationError(
            f"Duplicate column names detected: {dup_list}. Please give every column a unique name and re-upload."
        )

    df = df.copy()
    df.columns = raw_cols
    return df


def _check_duplicate_header_names_from_csv(data: bytes) -> None:
    """Catch duplicate CSV headers before pandas auto-renames them to .1, .2."""
    import csv

    text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise DataValidationError(
            "Could not decode the CSV file text. Please save it as UTF-8 and try again."
        )
    first_line = text.splitlines()[0] if text.splitlines() else ""
    if not first_line.strip():
        raise DataValidationError("The CSV file appears to be empty.")
    try:
        header = next(csv.reader([first_line]))
    except StopIteration:
        raise DataValidationError("The CSV file appears to be empty.")
    cleaned = [h.strip() for h in header]
    seen: set[str] = set()
    dups: list[str] = []
    for col in cleaned:
        key = col.lower()
        if key in seen and col not in dups:
            dups.append(col)
        seen.add(key)
    if dups:
        dup_list = ", ".join(f"'{c}'" for c in dups[:10])
        raise DataValidationError(
            f"Duplicate column names detected: {dup_list}. Please give every column a unique name and re-upload."
        )


def _check_duplicate_header_names_from_excel(data: bytes) -> None:
    """Catch duplicate Excel headers before pandas auto-renames them."""
    import openpyxl

    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise DataValidationError(
            f"Could not read the Excel file. Ensure it is a valid .xlsx workbook. ({exc})"
        ) from exc
    try:
        ws = wb.active
        if ws is None:
            raise DataValidationError("The Excel workbook has no active sheet.")
        first_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), None)
        if not first_row:
            raise DataValidationError("The Excel sheet appears to be empty.")
        cleaned = ["" if v is None else str(v).strip() for v in first_row]
        seen: set[str] = set()
        dups: list[str] = []
        for col in cleaned:
            if col == "":
                continue
            key = col.lower()
            if key in seen and col not in dups:
                dups.append(col)
            seen.add(key)
        if dups:
            dup_list = ", ".join(f"'{c}'" for c in dups[:10])
            raise DataValidationError(
                f"Duplicate column names detected: {dup_list}. Please give every column a unique name and re-upload."
            )
    finally:
        wb.close()


def load_table(
    source: str | Path | io.BytesIO | bytes,
    filename: str | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> pd.DataFrame:
    """Load a CSV or Excel file with strict validation and clear errors."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(f"File not found: {path.name}")
        size = path.stat().st_size
        if size == 0:
            raise DataValidationError("The file is empty (0 bytes).")
        if size > max_upload_bytes:
            mb = max_upload_bytes / (1024 * 1024)
            raise DataValidationError(
                f"File is too large ({size / (1024 * 1024):.1f} MB). Maximum allowed size is {mb:.0f} MB."
            )
        filename = filename or path.name
        raw = path.read_bytes()
    elif isinstance(source, bytes):
        raw = source
        if len(raw) == 0:
            raise DataValidationError("The uploaded file is empty (0 bytes).")
        if len(raw) > max_upload_bytes:
            mb = max_upload_bytes / (1024 * 1024)
            raise DataValidationError(
                f"File is too large ({len(raw) / (1024 * 1024):.1f} MB). Maximum allowed size is {mb:.0f} MB."
            )
    else:
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not raw:
            raise DataValidationError("The uploaded file is empty (0 bytes).")
        if len(raw) > max_upload_bytes:
            mb = max_upload_bytes / (1024 * 1024)
            raise DataValidationError(
                f"File is too large ({len(raw) / (1024 * 1024):.1f} MB). Maximum allowed size is {mb:.0f} MB."
            )

    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a .csv, .xlsx, or .xls file."
        )

    try:
        if ext == ".csv":
            _check_duplicate_header_names_from_csv(raw)
            df = None
            last_err: Exception | None = None
            for enc in ("utf-8-sig", "utf-8", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False)
                    break
                except UnicodeDecodeError as exc:
                    last_err = exc
                except pd.errors.EmptyDataError as exc:
                    raise DataValidationError("The CSV file contains no data.") from exc
                except pd.errors.ParserError as exc:
                    raise DataValidationError(
                        f"Could not parse the CSV file. Check delimiters and quoting. ({exc})"
                    ) from exc
            if df is None:
                raise DataValidationError(
                    f"Could not decode the CSV file text. ({last_err})"
                )
        else:
            if ext == ".xlsx":
                _check_duplicate_header_names_from_excel(raw)
            df = pd.read_excel(io.BytesIO(raw))
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(
            f"Could not read '{filename}'. Ensure the file is a valid CSV or Excel spreadsheet. ({exc})"
        ) from exc

    return _validate_dataframe_structure(df)


def maybe_sample_rows(
    df: pd.DataFrame,
    max_rows: int = DEFAULT_MAX_ROWS,
    random_state: int = 42,
) -> tuple[pd.DataFrame, int, int]:
    """Deterministically cap very large tables to keep training responsive."""
    original = len(df)
    if max_rows > 0 and original > max_rows:
        sampled = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)
        return sampled, original, len(sampled)
    return df, original, original


def detect_numeric_text_columns(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    """Identify object/string columns that actually store numeric values (e.g. '$1,200.50', '42%')."""
    exclude = exclude or set()
    detected: list[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        non_null = series.dropna()
        if len(non_null) < 5:
            continue
        sample = non_null.astype(str).str.strip()
        sample = sample[sample != ""]
        if len(sample) < 5:
            continue
        cleaned = sample.str.replace(_NUMERIC_CLEAN_RE, "", regex=True)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        if parsed.notna().mean() >= 0.85:
            detected.append(col)
    return detected


def coerce_numeric_text_series(series: pd.Series) -> pd.Series:
    """Convert a numeric-as-text series to float, stripping currency symbols, commas, spaces, and %."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    as_str = series.astype(str).str.strip()
    as_str = as_str.where(series.notna(), np.nan)
    cleaned = as_str.str.replace(_NUMERIC_CLEAN_RE, "", regex=True)
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan, "-": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def detect_date_columns(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    """Detect datetime columns or string columns that cleanly parse as dates."""
    exclude = exclude or set()
    date_cols: list[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            date_cols.append(col)
            continue
        if pd.api.types.is_numeric_dtype(series):
            continue
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        non_null = series.dropna()
        if len(non_null) < 5:
            continue
        sample = non_null.astype(str).str.strip()
        sample = sample[sample != ""].head(200)
        if len(sample) < 5:
            continue
        # Require at least one common date separator or ISO/month pattern so plain numbers aren't parsed as dates
        looks_like_date = sample.str.contains(r"[-/]|:\d{2}|[A-Za-z]{3}\s+\d", regex=True).mean() >= 0.7
        name_hint = any(tok in col.lower() for tok in ("date", "time", "timestamp", "created", "updated", "day", "month", "year"))
        if not looks_like_date and not name_hint:
            continue
        # Avoid treating plain numeric-as-text columns as dates
        if col in detect_numeric_text_columns(df[[col]]):
            continue
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.85 and parsed.nunique() >= 2:
            date_cols.append(col)
    return date_cols


def infer_task_type(y: pd.Series) -> tuple[TaskType, list[str]]:
    """Infer whether target is binary classification, multiclass classification, or regression."""
    non_null = y.dropna()
    if non_null.empty:
        raise DataValidationError("The target column contains only missing values.")
    n_unique = non_null.nunique()
    if n_unique < 2:
        raise DataValidationError(
            "The target column has only one unique value. A model needs at least two distinct values to learn."
        )

    is_bool = pd.api.types.is_bool_dtype(non_null)
    is_num = pd.api.types.is_numeric_dtype(non_null) and not is_bool

    if is_num:
        # Check if integer-coded categorical with low cardinality
        values = non_null.to_numpy()
        is_int_like = np.all(np.isfinite(values)) and np.all(np.equal(np.mod(values, 1), 0))
        if is_int_like and n_unique <= 2:
            classes = [str(int(c)) if float(c).is_integer() else str(c) for c in sorted(non_null.unique())]
            return "binary", classes
        if is_int_like and n_unique <= 10 and (n_unique / max(len(non_null), 1)) < 0.05:
            classes = [str(int(c)) if float(c).is_integer() else str(c) for c in sorted(non_null.unique())]
            return "multiclass", classes
        return "regression", []

    # Non-numeric target -> classification
    if n_unique > MAX_CLASSES:
        raise DataValidationError(
            f"The target column has {n_unique} unique classes, which exceeds the v1 limit of {MAX_CLASSES} classes."
        )
    classes = sorted(non_null.astype(str).unique().tolist())
    task: TaskType = "binary" if n_unique == 2 else "multiclass"
    return task, classes


def prepare_target_and_dedupe(
    df: pd.DataFrame,
    target: str,
    requested_task: TaskType | None = None,
) -> tuple[pd.DataFrame, TaskType, list[str], int, int]:
    """Validate target column, drop rows with missing target, remove exact duplicate rows."""
    if target not in df.columns:
        raise DataValidationError(
            f"Target column '{target}' was not found in the dataset. Available columns: {', '.join(df.columns[:15])}."
        )

    before_target_drop = len(df)
    cleaned = df.dropna(subset=[target]).copy()
    dropped_missing_target = before_target_drop - len(cleaned)

    if len(cleaned) == 0:
        raise DataValidationError(
            f"Target column '{target}' has no non-missing values."
        )

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    if len(cleaned) < MIN_ROWS:
        raise DataValidationError(
            f"Dataset has only {len(cleaned)} valid rows after removing missing targets and duplicates. "
            f"At least {MIN_ROWS} rows are required to train and evaluate reliably."
        )

    inferred_task, classes = infer_task_type(cleaned[target])
    task: TaskType = requested_task or inferred_task

    if task in ("binary", "multiclass"):
        n_unique = cleaned[target].nunique()
        if n_unique < 2:
            raise DataValidationError(
                f"Target column '{target}' has only one unique value."
            )
        if task == "binary" and n_unique > 2:
            task = "multiclass"
        if task == "multiclass" and n_unique > MAX_CLASSES:
            raise DataValidationError(
                f"Target column '{target}' has {n_unique} unique classes (maximum supported is {MAX_CLASSES})."
            )
        classes = sorted(cleaned[target].astype(str).unique().tolist())
        counts = cleaned[target].astype(str).value_counts()
        too_small = counts[counts < MIN_CLASS_COUNT]
        if not too_small.empty:
            details = ", ".join(f"'{k}' ({v} rows)" for k, v in too_small.items())
            raise DataValidationError(
                f"Each class must have at least {MIN_CLASS_COUNT} rows for reliable cross-validation. "
                f"Too few rows in: {details}."
            )
    else:
        numeric_y = pd.to_numeric(cleaned[target], errors="coerce")
        if numeric_y.isna().any():
            raise DataValidationError(
                f"Regression target '{target}' contains non-numeric values."
            )
        cleaned[target] = numeric_y.astype(float)
        if cleaned[target].nunique() < 2:
            raise DataValidationError(
                f"Target column '{target}' has only one unique value."
            )
        classes = []

    return cleaned, task, classes, duplicates_removed, dropped_missing_target


def split_train_test(
    df: pd.DataFrame,
    target: str,
    task: TaskType,
    time_column: str | None = None,
    use_time_split: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, SplitStrategy]:
    """Split off the holdout test set BEFORE fitting any transformer, selector, or model."""
    y = df[target].copy()
    if task in ("binary", "multiclass"):
        y = y.astype(str)
    else:
        y = pd.to_numeric(y, errors="coerce").astype(float)

    X = df.drop(columns=[target]).copy()

    if use_time_split and time_column and time_column in X.columns:
        try:
            ts = pd.to_datetime(X[time_column], errors="coerce", format="mixed")
        except (TypeError, ValueError):
            ts = pd.to_datetime(X[time_column], errors="coerce")
        if ts.notna().mean() < 0.7:
            raise DataValidationError(
                f"Time column '{time_column}' could not be parsed as dates for more than 70% of rows."
            )
        order = ts.sort_values(kind="mergesort", na_position="first").index
        X = X.loc[order].reset_index(drop=True)
        y = y.loc[order].reset_index(drop=True)
        split_idx = int(len(X) * (1.0 - test_size))
        split_idx = max(10, min(split_idx, len(X) - 5))
        return (
            X.iloc[:split_idx].copy(),
            X.iloc[split_idx:].copy(),
            y.iloc[:split_idx].copy(),
            y.iloc[split_idx:].copy(),
            "time",
        )

    if task in ("binary", "multiclass"):
        counts = y.value_counts()
        can_stratify = (counts >= 2).all() and len(y) * test_size >= len(counts)
        if can_stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            return X_train, X_test, y_train, y_test, "stratified"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, "random"


def profile_dataframe(
    df: pd.DataFrame,
    target: str | None = None,
    task: TaskType | None = None,
) -> dict[str, Any]:
    """Compute summary statistics ONLY (never raw rows — safe to send to an LLM)."""
    n_rows, n_cols = df.shape
    missing_pct = {col: round(float(df[col].isna().mean() * 100), 2) for col in df.columns}
    nunique = {col: int(df[col].nunique(dropna=True)) for col in df.columns}
    dtypes = {col: str(df[col].dtype) for col in df.columns}

    exclude = {target} if target else set()
    numeric_text_cols = detect_numeric_text_columns(df, exclude=exclude)
    date_cols = detect_date_columns(df, exclude=exclude)

    numeric_summary: dict[str, dict[str, float]] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if s.empty:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        outlier_frac = 0.0
        if iqr > 0:
            outlier_frac = float(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean())
        numeric_summary[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()) if len(s) > 1 else 0.0, 4),
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "max": round(float(s.max()), 4),
            "skew": round(float(s.skew()) if len(s) > 2 else 0.0, 3),
            "outlier_pct": round(outlier_frac * 100, 2),
        }

    categorical_summary: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        if col in numeric_summary or col in date_cols:
            continue
        s = df[col].dropna().astype(str)
        if s.empty:
            categorical_summary[col] = {"unique": 0, "top_pct": 0.0, "rare_count": 0}
            continue
        vc = s.value_counts(normalize=True)
        categorical_summary[col] = {
            "unique": int(vc.size),
            "top_pct": round(float(vc.iloc[0] * 100), 2),
            "rare_count": int((vc < 0.02).sum()),
        }

    target_info: dict[str, Any] = {}
    if target and target in df.columns:
        t = df[target].dropna()
        if task in ("binary", "multiclass") or not pd.api.types.is_numeric_dtype(t):
            vc = t.astype(str).value_counts()
            target_info = {
                "type": task or "classification",
                "class_counts": {str(k): int(v) for k, v in vc.items()},
                "minority_ratio": round(float(vc.min() / max(vc.max(), 1)), 4) if not vc.empty else 0.0,
            }
        else:
            target_info = {
                "type": "regression",
                "mean": round(float(t.mean()), 4),
                "std": round(float(t.std()) if len(t) > 1 else 0.0, 4),
                "min": round(float(t.min()), 4),
                "median": round(float(t.median()), 4),
                "max": round(float(t.max()), 4),
            }

    correlations: dict[str, float] = {}
    if target and target in df.columns and pd.api.types.is_numeric_dtype(df[target]):
        num_df = df.select_dtypes(include=[np.number])
        if target in num_df.columns and num_df.shape[1] >= 2:
            corr_s = num_df.corr()[target].drop(labels=[target], errors="ignore").dropna()
            top = corr_s.reindex(corr_s.abs().sort_values(ascending=False).index).head(8)
            correlations = {str(k): round(float(v), 4) for k, v in top.items()}

    high_missing_cols = [c for c, pct in missing_pct.items() if pct >= 50.0]
    empty_cols = [c for c, pct in missing_pct.items() if pct == 100.0]
    constant_cols = [c for c, u in nunique.items() if u <= 1]
    multilabel_cols = detect_multilabel_columns(df, exclude=exclude)
    geo_cols = detect_geo_columns(df, exclude=exclude)
    currency_warns = detect_mixed_currency_warnings(df, exclude=exclude)
    post_outcome_cols = detect_post_outcome_columns(list(df.columns), exclude=exclude)

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_pct": missing_pct,
        "nunique": nunique,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "numeric_text_columns": numeric_text_cols,
        "date_columns": date_cols,
        "multilabel_columns": multilabel_cols,
        "geo_columns": geo_cols,
        "currency_warnings": currency_warns,
        "post_outcome_columns": post_outcome_cols,
        "high_missing_columns": high_missing_cols,
        "empty_columns": empty_cols,
        "constant_columns": constant_cols,
        "target_info": target_info,
        "top_correlations": correlations,
    }


_ADDRESS_HINT_RE = re.compile(r"(address|street|road|locality|verbose|description|summary|comment|notes|review|url|link)", re.IGNORECASE)
_COST_HINT_RE = re.compile(r"(cost|price|salary|revenue|amount|fee|fare|income|spend|budget|wage)", re.IGNORECASE)
_CURRENCY_HINT_RE = re.compile(r"(currency|curr\b|country)", re.IGNORECASE)
_POST_OUTCOME_RE = re.compile(
    r"(^votes$|\bvotes\b|aggregate.?rating|rating.?color|rating.?text|review.?count|"
    r"num.?reviews|\bstars\b|final.?score|outcome|churn.?date|cancel.?date|cancellation|"
    r"refund|terminated|attrition.?reason|status.?after|post.?)",
    re.IGNORECASE,
)


def detect_multilabel_columns(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    """Detect short comma-separated tag columns (e.g. 'French, Japanese, Desserts')."""
    exclude = exclude or set()
    detected: list[str] = []
    for col in df.columns:
        if col in exclude or _ADDRESS_HINT_RE.search(col):
            continue
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        non_null = series.dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        if len(non_null) < 10:
            continue
        sample = non_null.head(300)
        comma_frac = float(sample.str.contains(",", regex=False).mean())
        if comma_frac < 0.25:
            continue
        avg_len = float(sample.str.len().mean())
        avg_tags = float(sample.str.count(",").mean() + 1.0)
        # Ensure concise tag lists rather than prose or mailing addresses
        if avg_len <= 70 and avg_tags <= 7.0 and not sample.str.contains(r"\d{3,}", regex=True).mean() > 0.2:
            detected.append(col)
    return detected


def detect_geo_columns(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    """Detect a (latitude, longitude) numeric column pair if present."""
    exclude = exclude or set()
    lat_col: str | None = None
    lon_col: str | None = None
    for col in df.columns:
        if col in exclude or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        low = col.strip().lower()
        s = df[col].dropna()
        if s.empty:
            continue
        if ("lat" in low and "plat" not in low and "flat" not in low) and s.between(-90, 90).mean() >= 0.95:
            lat_col = col
        elif ("lon" in low or "lng" in low) and s.between(-180, 180).mean() >= 0.95:
            lon_col = col
    if lat_col and lon_col and lat_col != lon_col:
        return [lat_col, lon_col]
    return []


def detect_mixed_currency_warnings(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    """Warn when numeric cost/price columns sit alongside multiple currencies or countries."""
    exclude = exclude or set()
    unit_cols = [
        c for c in df.columns
        if c not in exclude and _CURRENCY_HINT_RE.search(c) and df[c].nunique(dropna=True) >= 2
    ]
    if not unit_cols:
        return []
    cost_cols = [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c]) and _COST_HINT_RE.search(c)
    ]
    warnings: list[str] = []
    for cc in cost_cols:
        u_list = ", ".join(f"'{u}' ({df[u].nunique(dropna=True)} values)" for u in unit_cols[:2])
        warnings.append(
            f"Column '{cc}' may mix different currencies/scales alongside {u_list}. "
            "Raw numeric comparisons across countries can mislead the model."
        )
    return warnings


def detect_post_outcome_columns(columns: list[str], exclude: set[str] | None = None) -> list[str]:
    """Flag column names that commonly represent post-launch / post-outcome measurements."""
    exclude = exclude or set()
    flagged: list[str] = []
    for col in columns:
        if col in exclude:
            continue
        if _POST_OUTCOME_RE.search(col.strip()):
            flagged.append(col)
    return flagged


def derive_binary_target(
    df: pd.DataFrame,
    source_col: str,
    operator: str,
    threshold: float,
    new_target_name: str,
    filter_col: str | None = None,
    filter_gt: float | None = None,
    drop_source_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Create a derived binary target column (e.g. 'Aggregate rating > 0' or '>= 3.5').

    Optionally filters rows first (e.g. only rows where 'Aggregate rating > 0') and drops
    source/outcome columns so the model cannot leak the answer.
    """
    if source_col not in df.columns:
        raise DataValidationError(f"Source column '{source_col}' not found in dataset.")
    out = df.copy()
    if filter_col and filter_col in out.columns and filter_gt is not None:
        fvals = pd.to_numeric(out[filter_col], errors="coerce")
        out = out.loc[fvals > float(filter_gt)].copy()

    vals = pd.to_numeric(out[source_col], errors="coerce")
    valid = vals.notna()
    out = out.loc[valid].copy()
    vals = vals.loc[valid]

    if operator == ">":
        out[new_target_name] = (vals > float(threshold)).astype(int)
    elif operator == ">=":
        out[new_target_name] = (vals >= float(threshold)).astype(int)
    elif operator == "<":
        out[new_target_name] = (vals < float(threshold)).astype(int)
    elif operator == "<=":
        out[new_target_name] = (vals <= float(threshold)).astype(int)
    else:
        raise DataValidationError(f"Unsupported comparison operator '{operator}'.")

    to_drop = [c for c in (drop_source_cols or [source_col]) if c in out.columns and c != new_target_name]
    if to_drop:
        out = out.drop(columns=to_drop)
    return out.reset_index(drop=True)
