"""Scikit-learn preprocessing pipelines, model training, CV selection, and single test scoring."""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import BallTree
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.schemas import CleaningPlan, CVResult, SplitStrategy, TaskType

_NUMERIC_CLEAN_RE = re.compile(r"[,$€£¥%\s]")


class NumericTextCleaner(BaseEstimator, TransformerMixin):
    """Parse numeric values stored as strings (e.g., '$1,200.50', '42%')."""

    def fit(self, X: Any, y: Any = None) -> NumericTextCleaner:
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X)
        out = pd.DataFrame(index=df.index)
        for idx, col in enumerate(df.columns):
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                out[idx] = pd.to_numeric(s, errors="coerce")
            else:
                as_str = s.astype(str).str.strip().where(s.notna(), np.nan)
                cleaned = as_str.str.replace(_NUMERIC_CLEAN_RE, "", regex=True)
                cleaned = cleaned.replace(
                    {"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan, "-": np.nan}
                )
                out[idx] = pd.to_numeric(cleaned, errors="coerce")
        return out.to_numpy(dtype=float)


class IQRCapper(BaseEstimator, TransformerMixin):
    """Clip numeric outliers to [Q1 - 1.5*IQR, Q3 + 1.5*IQR] fitted on training data only."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> IQRCapper:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = np.where(iqr > 0, q1 - self.factor * iqr, -np.inf)
        self.upper_ = np.where(iqr > 0, q3 + self.factor * iqr, np.inf)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return np.clip(arr, self.lower_, self.upper_)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group rare categorical values (below min_freq in training data) into '__other__'."""

    def __init__(self, min_freq: float = 0.02) -> None:
        self.min_freq = min_freq

    def fit(self, X: Any, y: Any = None) -> RareCategoryGrouper:
        df = pd.DataFrame(X).astype(str)
        self.keep_values_: list[set[str]] = []
        n = max(len(df), 1)
        for col in df.columns:
            vc = df[col].value_counts() / n
            self.keep_values_.append(set(vc[vc >= self.min_freq].index.tolist()))
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X).astype(str).copy()
        for idx, col in enumerate(df.columns):
            allowed = self.keep_values_[idx]
            df[col] = df[col].where(df[col].isin(allowed), "__other__")
        return df.to_numpy(dtype=object)


class DatePartExtractor(BaseEstimator, TransformerMixin):
    """Expand date/datetime columns into calendar numeric features."""

    def fit(self, X: Any, y: Any = None) -> DatePartExtractor:
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X)
        parts: list[np.ndarray] = []
        for col in df.columns:
            try:
                dt = pd.to_datetime(df[col], errors="coerce", format="mixed")
            except (TypeError, ValueError):
                dt = pd.to_datetime(df[col], errors="coerce")
            year = dt.dt.year.to_numpy(dtype=float)
            month = dt.dt.month.to_numpy(dtype=float)
            day = dt.dt.day.to_numpy(dtype=float)
            dow = dt.dt.day_of_week.to_numpy(dtype=float)
            is_weekend = (dow >= 5).astype(float)
            is_weekend[np.isnan(dow)] = np.nan
            ordinal = (dt.astype("int64") // 86_400_000_000_000).to_numpy(dtype=float)
            ordinal[dt.isna().to_numpy()] = np.nan
            parts.extend([year, month, day, dow, is_weekend, ordinal])
        if not parts:
            return np.empty((len(df), 0), dtype=float)
        return np.column_stack(parts)


class MultiLabelTagEncoder(BaseEstimator, TransformerMixin):
    """Parse comma-separated tag columns (e.g. 'Cuisines') into tag_count + top binary indicators."""

    def __init__(self, max_tags: int = 15) -> None:
        self.max_tags = max_tags

    def _split_tags(self, val: Any) -> list[str]:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return []
        text = str(val).strip()
        if not text or text.lower() in {"nan", "none", "missing"}:
            return []
        return [t.strip().lower() for t in text.split(",") if t.strip()]

    def fit(self, X: Any, y: Any = None) -> MultiLabelTagEncoder:
        from collections import Counter

        df = pd.DataFrame(X)
        self.top_tags_: list[list[str]] = []
        self.feature_names_: list[str] = []
        for col in df.columns:
            counts: Counter[str] = Counter()
            for v in df[col]:
                for tag in set(self._split_tags(v)):
                    counts[tag] += 1
            chosen = [t for t, _ in counts.most_common(self.max_tags)]
            self.top_tags_.append(chosen)
            self.feature_names_.append(f"{col}__count")
            for t in chosen:
                self.feature_names_.append(f"{col}__{t}")
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X)
        cols_out: list[np.ndarray] = []
        for idx, col in enumerate(df.columns):
            tags_per_row = [set(self._split_tags(v)) for v in df[col]]
            cols_out.append(np.array([len(ts) for ts in tags_per_row], dtype=float))
            for tag in self.top_tags_[idx]:
                cols_out.append(np.array([1.0 if tag in ts else 0.0 for ts in tags_per_row], dtype=float))
        if not cols_out:
            return np.empty((len(df), 0), dtype=float)
        return np.column_stack(cols_out)


class GeoDensityTransformer(BaseEstimator, TransformerMixin):
    """Compute nearby venue density (1km, 5km, 5th-nearest dist) using training coordinates ONLY."""

    def fit(self, X: Any, y: Any = None) -> GeoDensityTransformer:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1 or arr.shape[1] < 2:
            self.valid_ = False
            return self
        lat = np.clip(arr[:, 0], -90.0, 90.0)
        lon = np.clip(arr[:, 1], -180.0, 180.0)
        mask = np.isfinite(lat) & np.isfinite(lon)
        if mask.sum() < 10:
            self.valid_ = False
            return self
        self.train_coords_rad_ = np.radians(np.column_stack([lat[mask], lon[mask]]))
        self.tree_ = BallTree(self.train_coords_rad_, metric="haversine")
        self.median_lat_ = float(np.median(lat[mask]))
        self.median_lon_ = float(np.median(lon[mask]))
        self.valid_ = True
        self.is_fit_n_ = int(mask.sum())
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        n = len(arr)
        if not getattr(self, "valid_", False) or arr.ndim == 1 or arr.shape[1] < 2:
            return np.zeros((n, 3), dtype=float)
        lat = np.where(np.isfinite(arr[:, 0]), np.clip(arr[:, 0], -90.0, 90.0), self.median_lat_)
        lon = np.where(np.isfinite(arr[:, 1]), np.clip(arr[:, 1], -180.0, 180.0), self.median_lon_)
        coords_rad = np.radians(np.column_stack([lat, lon]))
        earth_km = 6371.0088
        c1 = self.tree_.query_radius(coords_rad, r=1.0 / earth_km, count_only=True)
        c5 = self.tree_.query_radius(coords_rad, r=5.0 / earth_km, count_only=True)
        # Subtract self when scoring training rows (exact match dist ~ 0)
        k = min(6, self.is_fit_n_)
        dists, _ = self.tree_.query(coords_rad, k=k)
        is_self = dists[:, 0] < 1e-9
        c1 = np.maximum(c1 - is_self.astype(int), 0)
        c5 = np.maximum(c5 - is_self.astype(int), 0)
        # Distance to 5th nearest other venue (in km, capped at 50km)
        kth = dists[:, -1] * earth_km
        kth = np.clip(kth, 0.0, 50.0)
        return np.column_stack([np.log1p(c1), np.log1p(c5), kth])


def get_metric_config(task: TaskType) -> tuple[str, str, bool]:
    """Return (sklearn_scoring, display_name, higher_is_better)."""
    if task == "binary":
        return "roc_auc", "ROC AUC", True
    if task == "multiclass":
        return "f1_macro", "Macro F1", True
    return "neg_mean_absolute_error", "MAE", False


def available_models(task: TaskType) -> dict[str, str]:
    """Human-readable names of supported models for a task."""
    if task in ("binary", "multiclass"):
        return {
            "baseline": "Baseline (Dummy)",
            "logistic_regression": "Logistic Regression",
            "random_forest": "Random Forest",
            "gradient_boosting": "Gradient Boosting",
        }
    return {
        "baseline": "Baseline (Dummy)",
        "ridge": "Ridge Regression",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }


def _build_estimator(model_key: str, task: TaskType, random_state: int = 42) -> Any:
    if task in ("binary", "multiclass"):
        if model_key == "baseline":
            return DummyClassifier(strategy="prior")
        if model_key == "logistic_regression":
            return LogisticRegression(max_iter=1000, random_state=random_state)
        if model_key == "random_forest":
            return RandomForestClassifier(
                n_estimators=100, random_state=random_state, n_jobs=-1
            )
        if model_key == "gradient_boosting":
            return HistGradientBoostingClassifier(
                max_iter=100, early_stopping=True, random_state=random_state
            )
    else:
        if model_key == "baseline":
            return DummyRegressor(strategy="median")
        if model_key == "ridge":
            return Ridge(alpha=1.0)
        if model_key == "random_forest":
            return RandomForestRegressor(
                n_estimators=100, random_state=random_state, n_jobs=-1
            )
        if model_key == "gradient_boosting":
            return HistGradientBoostingRegressor(
                max_iter=100, early_stopping=True, random_state=random_state
            )
    raise ValueError(f"Unknown model key '{model_key}' for task '{task}'.")


def _param_distributions(model_key: str, task: TaskType) -> dict[str, list[Any]]:
    if model_key == "logistic_regression":
        return {"model__C": [0.05, 0.2, 0.5, 1.0, 3.0, 10.0]}
    if model_key == "ridge":
        return {"model__alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 50.0]}
    if model_key == "random_forest":
        return {
            "model__n_estimators": [100, 150, 250],
            "model__max_depth": [None, 6, 12, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
    if model_key == "gradient_boosting":
        return {
            "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
            "model__max_depth": [None, 4, 6, 10],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [10, 20, 40],
        }
    return {}


def classify_feature_columns(
    X: pd.DataFrame,
    numeric_text_cols: list[str] | None = None,
    date_cols: list[str] | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Split feature names into (numeric, numeric_text, date, categorical)."""
    num_text_set = set(numeric_text_cols or [])
    date_set = set(date_cols or [])
    numeric: list[str] = []
    num_text: list[str] = []
    dates: list[str] = []
    categorical: list[str] = []

    for col in X.columns:
        if col in date_set or pd.api.types.is_datetime64_any_dtype(X[col]):
            dates.append(col)
        elif col in num_text_set:
            num_text.append(col)
        elif pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, num_text, dates, categorical


def build_preprocessor(
    X_columns: pd.DataFrame,
    cleaning_plan: CleaningPlan,
    numeric_text_cols: list[str] | None = None,
    date_cols: list[str] | None = None,
    multilabel_cols: list[str] | None = None,
    geo_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer implementing the CleaningPlan."""
    ml_set = set(c for c in (multilabel_cols or []) if c in X_columns.columns)
    numeric, num_text, dates, categorical = classify_feature_columns(
        X_columns,
        numeric_text_cols=numeric_text_cols if cleaning_plan.repair_numeric_text else [],
        date_cols=date_cols if cleaning_plan.extract_date_parts else [],
    )
    # Remove multi-label columns from flat categorical encoding so they get parsed into tags + count
    categorical = [c for c in categorical if c not in ml_set]
    ml_list = [c for c in (multilabel_cols or []) if c in X_columns.columns]

    if not cleaning_plan.repair_numeric_text and numeric_text_cols:
        categorical.extend([c for c in numeric_text_cols if c in X_columns.columns and c not in categorical and c not in ml_set])
    if not cleaning_plan.extract_date_parts and date_cols:
        dates = []

    if cleaning_plan.numeric_impute == "zero":
        num_imputer = SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)
    else:
        num_imputer = SimpleImputer(strategy=cleaning_plan.numeric_impute, keep_empty_features=True)

    num_steps: list[tuple[str, Any]] = [("imputer", num_imputer)]
    if cleaning_plan.outlier_strategy == "clip_iqr":
        num_steps.append(("capper", IQRCapper(factor=1.5)))
    num_steps.append(("scaler", StandardScaler()))

    num_text_steps: list[tuple[str, Any]] = [
        ("clean_text", NumericTextCleaner()),
        ("imputer", clone(num_imputer)),
    ]
    if cleaning_plan.outlier_strategy == "clip_iqr":
        num_text_steps.append(("capper", IQRCapper(factor=1.5)))
    num_text_steps.append(("scaler", StandardScaler()))

    if cleaning_plan.categorical_impute == "missing":
        cat_imputer = SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)
    else:
        cat_imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)

    cat_steps: list[tuple[str, Any]] = [
        ("imputer", cat_imputer),
        ("rare", RareCategoryGrouper(min_freq=cleaning_plan.rare_category_min_freq)),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30),
        ),
    ]

    date_steps: list[tuple[str, Any]] = [
        ("extract", DatePartExtractor()),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ]

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("num", Pipeline(num_steps), numeric))
    if num_text:
        transformers.append(("num_text", Pipeline(num_text_steps), num_text))
    if categorical:
        transformers.append(("cat", Pipeline(cat_steps), categorical))
    if ml_list:
        transformers.append(("multilabel", Pipeline([("tags", MultiLabelTagEncoder(max_tags=15)), ("scaler", StandardScaler())]), ml_list))
    if geo_cols and len(geo_cols) == 2 and all(c in X_columns.columns for c in geo_cols):
        transformers.append(("geo_density", Pipeline([("geo", GeoDensityTransformer()), ("scaler", StandardScaler())]), list(geo_cols)))
    if dates:
        transformers.append(("date", Pipeline(date_steps), dates))

    if not transformers:
        raise ValueError("No usable feature columns remain after filtering.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(
    X_sample: pd.DataFrame,
    cleaning_plan: CleaningPlan,
    model_key: str,
    task: TaskType,
    numeric_text_cols: list[str] | None = None,
    date_cols: list[str] | None = None,
    multilabel_cols: list[str] | None = None,
    geo_cols: list[str] | None = None,
    random_state: int = 42,
    model_params: dict[str, Any] | None = None,
) -> Pipeline:
    """Build an unfitted end-to-end scikit-learn Pipeline."""
    preprocessor = build_preprocessor(
        X_sample,
        cleaning_plan=cleaning_plan,
        numeric_text_cols=numeric_text_cols,
        date_cols=date_cols,
        multilabel_cols=multilabel_cols,
        geo_cols=geo_cols,
    )
    estimator = _build_estimator(model_key, task, random_state=random_state)
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    if model_params:
        pipe.set_params(**model_params)
    return pipe


def build_cv_splitter(
    y_train: pd.Series,
    task: TaskType,
    split_strategy: SplitStrategy,
    random_state: int = 42,
    max_splits: int = 5,
) -> Any:
    """Build the cross-validation splitter matched to the task and split strategy."""
    if split_strategy == "time":
        n_splits = max(2, min(max_splits, len(y_train) // 15))
        return TimeSeriesSplit(n_splits=n_splits)
    if task in ("binary", "multiclass"):
        min_class = int(y_train.astype(str).value_counts().min())
        n_splits = max(2, min(max_splits, min_class))
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_splits = max(2, min(max_splits, len(y_train) // 10))
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _normalize_score(raw_score: float, higher_is_better: bool) -> float:
    return float(raw_score) if higher_is_better else float(-raw_score)


def _is_better(score_a: float, score_b: float, higher_is_better: bool) -> bool:
    return score_a > score_b if higher_is_better else score_a < score_b


def train_and_select_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: TaskType,
    cleaning_plan: CleaningPlan,
    split_strategy: SplitStrategy = "stratified",
    model_keys: list[str] | None = None,
    numeric_text_cols: list[str] | None = None,
    date_cols: list[str] | None = None,
    multilabel_cols: list[str] | None = None,
    geo_cols: list[str] | None = None,
    random_state: int = 42,
    n_iter_search: int = 4,
) -> tuple[Pipeline, str, dict[str, Any], list[CVResult], float]:
    """Cross-validate candidate models on training data ONLY and tune the winner.

    Returns:
        (fitted_best_pipeline, best_model_key, best_params, cv_results, baseline_cv_score)
    """
    catalog = available_models(task)
    if not model_keys:
        keys = list(catalog.keys())
    else:
        keys = [k for k in model_keys if k in catalog]
        if "baseline" not in keys:
            keys.insert(0, "baseline")
        if len(keys) < 2:
            keys = list(catalog.keys())

    scoring, metric_name, higher_is_better = get_metric_config(task)
    cv = build_cv_splitter(y_train, task, split_strategy, random_state=random_state)

    cv_results: list[CVResult] = []
    baseline_score = 0.0

    for key in keys:
        t0 = time.perf_counter()
        pipe = build_pipeline(
            X_train,
            cleaning_plan=cleaning_plan,
            model_key=key,
            task=task,
            numeric_text_cols=numeric_text_cols,
            date_cols=date_cols,
            multilabel_cols=multilabel_cols,
            geo_cols=geo_cols,
            random_state=random_state,
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )
        elapsed = time.perf_counter() - t0
        test_vals = scores["test_score"]
        train_vals = scores["train_score"]
        cv_mean = _normalize_score(float(np.nanmean(test_vals)), higher_is_better)
        cv_std = float(np.nanstd(test_vals))
        train_mean = _normalize_score(float(np.nanmean(train_vals)), higher_is_better)
        if key == "baseline":
            baseline_score = cv_mean

        cv_results.append(
            CVResult(
                model_name=key,
                cv_score=round(cv_mean, 5),
                cv_std=round(cv_std, 5),
                train_score=round(train_mean, 5),
                metric_name=metric_name,
                higher_is_better=higher_is_better,
                is_baseline=(key == "baseline"),
                fit_seconds=round(elapsed, 3),
            )
        )

    candidates = [r for r in cv_results if not r.is_baseline]
    best_res = candidates[0]
    for r in candidates[1:]:
        if _is_better(r.cv_score, best_res.cv_score, higher_is_better):
            best_res = r

    best_key = best_res.model_name
    best_params: dict[str, Any] = {}

    # Small random search on the winning model (training data only)
    grid = _param_distributions(best_key, task)
    if grid and n_iter_search > 0:
        total_combos = 1
        for vals in grid.values():
            total_combos *= len(vals)
        n_iter = min(n_iter_search, total_combos)
        base_pipe = build_pipeline(
            X_train,
            cleaning_plan=cleaning_plan,
            model_key=best_key,
            task=task,
            numeric_text_cols=numeric_text_cols,
            date_cols=date_cols,
            multilabel_cols=multilabel_cols,
            geo_cols=geo_cols,
            random_state=random_state,
        )
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            base_pipe,
            param_distributions=grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            random_state=random_state,
            return_train_score=True,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        tuned_cv = _normalize_score(float(search.best_score_), higher_is_better)
        idx = int(search.best_index_)
        tuned_train = _normalize_score(
            float(search.cv_results_["mean_train_score"][idx]), higher_is_better
        )
        tuned_std = float(search.cv_results_["std_test_score"][idx])

        if _is_better(tuned_cv, best_res.cv_score, higher_is_better):
            best_params = dict(search.best_params_)
            fitted_best = search.best_estimator_
            cv_results.append(
                CVResult(
                    model_name=f"{best_key} (tuned)",
                    cv_score=round(tuned_cv, 5),
                    cv_std=round(tuned_std, 5),
                    train_score=round(tuned_train, 5),
                    metric_name=metric_name,
                    higher_is_better=higher_is_better,
                    is_tuned=True,
                    params=best_params,
                    fit_seconds=round(elapsed, 3),
                )
            )
        else:
            fitted_best = build_pipeline(
                X_train,
                cleaning_plan=cleaning_plan,
                model_key=best_key,
                task=task,
                numeric_text_cols=numeric_text_cols,
                date_cols=date_cols,
                multilabel_cols=multilabel_cols,
                geo_cols=geo_cols,
                random_state=random_state,
            )
            fitted_best.fit(X_train, y_train)
    else:
        fitted_best = build_pipeline(
            X_train,
            cleaning_plan=cleaning_plan,
            model_key=best_key,
            task=task,
            numeric_text_cols=numeric_text_cols,
            date_cols=date_cols,
            multilabel_cols=multilabel_cols,
            geo_cols=geo_cols,
            random_state=random_state,
        )
        fitted_best.fit(X_train, y_train)

    return fitted_best, best_key, best_params, cv_results, baseline_score


def score_predictions(
    fitted_pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    task: TaskType,
) -> float:
    """Evaluate a fitted pipeline on a dataset using the task's primary metric."""
    if task == "binary":
        proba = fitted_pipeline.predict_proba(X)
        classes = list(fitted_pipeline.named_steps["model"].classes_)
        pos_idx = 1 if len(classes) > 1 else 0
        pos_label = classes[pos_idx]
        y_bin = (y.astype(str) == str(pos_label)).astype(int)
        return round(float(roc_auc_score(y_bin, proba[:, pos_idx])), 5)
    if task == "multiclass":
        preds = fitted_pipeline.predict(X)
        return round(float(f1_score(y.astype(str), pd.Series(preds).astype(str), average="macro")), 5)
    preds = fitted_pipeline.predict(X)
    return round(float(mean_absolute_error(y.astype(float), preds)), 5)


def evaluate_once_on_test(
    fitted_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: TaskType,
    cleaning_plan: CleaningPlan,
    numeric_text_cols: list[str] | None = None,
    date_cols: list[str] | None = None,
    multilabel_cols: list[str] | None = None,
    geo_cols: list[str] | None = None,
    random_state: int = 42,
) -> tuple[float, float]:
    """Final holdout evaluation — call ONCE at the end of a run."""
    model_test_score = score_predictions(fitted_pipeline, X_test, y_test, task)

    baseline_pipe = build_pipeline(
        X_train,
        cleaning_plan=cleaning_plan,
        model_key="baseline",
        task=task,
        numeric_text_cols=numeric_text_cols,
        date_cols=date_cols,
        multilabel_cols=multilabel_cols,
        geo_cols=geo_cols,
        random_state=random_state,
    )
    baseline_pipe.fit(X_train, y_train)
    baseline_test_score = score_predictions(baseline_pipe, X_test, y_test, task)
    return model_test_score, baseline_test_score


def extract_feature_importances(
    fitted_pipeline: Pipeline,
    X_columns: list[str],
    top_n: int = 15,
    X_train: pd.DataFrame | None = None,
    y_train: pd.Series | None = None,
    task: TaskType | None = None,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Extract readable feature importances, falling back to permutation importance on training data.

    Always returns a sorted list of {"feature", "importance", "method"} dicts (normalized to sum to 1).
    """
    model = fitted_pipeline.named_steps.get("model")
    pre = fitted_pipeline.named_steps.get("preprocess")
    if model is None or pre is None:
        return []

    raw_importances: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        raw_importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_importances is not None and raw_importances.size > 0:
        names: list[str] = []
        for name, transformer, cols in pre.transformers_:
            if name == "remainder" or not cols:
                continue
            if name == "cat":
                ohe = transformer.named_steps.get("onehot")
                if ohe is not None and hasattr(ohe, "get_feature_names_out"):
                    try:
                        names.extend(list(ohe.get_feature_names_out(cols)))
                        continue
                    except Exception:
                        pass
                names.extend([f"{c}" for c in cols])
            elif name == "date":
                for c in cols:
                    for suffix in ("year", "month", "day", "dayofweek", "is_weekend", "ordinal_day"):
                        names.append(f"{c}__{suffix}")
            elif name == "multilabel":
                enc = transformer.named_steps.get("tags")
                if enc is not None and hasattr(enc, "feature_names_"):
                    names.extend(list(enc.feature_names_))
                else:
                    names.extend(list(cols))
            elif name == "geo_density":
                names.extend(["geo_nearby_1km_log", "geo_nearby_5km_log", "geo_dist_5th_km"])
            else:
                names.extend(list(cols))

        if len(names) != len(raw_importances):
            names = [f"feature_{i}" for i in range(len(raw_importances))]

        pairs = sorted(zip(names, raw_importances), key=lambda x: abs(x[1]), reverse=True)
        total = float(sum(abs(v) for _, v in pairs)) or 1.0
        return [
            {"feature": str(n), "importance": round(float(abs(v) / total), 5), "method": "model_native"}
            for n, v in pairs[:top_n]
        ]

    # Fallback for estimators without native feature_importances_ / coef_ (e.g. HistGradientBoosting*)
    if X_train is not None and y_train is not None and task is not None and len(X_train) >= 10:
        scoring, _, _ = get_metric_config(task)
        if len(X_train) > 1000:
            sample_idx = X_train.sample(n=1000, random_state=random_state).index
            X_eval = X_train.loc[sample_idx]
            y_eval = y_train.loc[sample_idx]
        else:
            X_eval = X_train
            y_eval = y_train
        try:
            perm = permutation_importance(
                fitted_pipeline,
                X_eval,
                y_eval,
                scoring=scoring,
                n_repeats=5,
                random_state=random_state,
                n_jobs=1,
            )
            vals = np.maximum(perm.importances_mean, 0.0)
            col_names = list(X_eval.columns) if len(X_eval.columns) == len(vals) else list(X_columns)
            if len(col_names) != len(vals):
                return []
            pairs = sorted(zip(col_names, vals), key=lambda x: x[1], reverse=True)
            total = float(sum(v for _, v in pairs))
            if total <= 0:
                return []
            return [
                {"feature": str(n), "importance": round(float(v / total), 5), "method": "permutation_training"}
                for n, v in pairs[:top_n]
            ]
        except Exception:
            return []

    return []
