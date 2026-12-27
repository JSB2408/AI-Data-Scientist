"""Pydantic models for shared run state and validated agent decisions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


TaskType = Literal["binary", "multiclass", "regression"]
NumericImputeStrategy = Literal["median", "mean", "zero"]
CategoricalImputeStrategy = Literal["missing", "most_frequent"]
OutlierStrategy = Literal["none", "clip_iqr"]
SplitStrategy = Literal["stratified", "random", "time"]
AuditSeverity = Literal["high", "medium", "info"]
AuditAction = Literal["drop", "warn", "recommend_time_split", "info"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DecisionEntry(BaseModel):
    agent: str
    decision: str
    reason: str
    time: str = Field(default_factory=utc_now_iso)


class CleaningPlan(BaseModel):
    numeric_impute: NumericImputeStrategy = "median"
    categorical_impute: CategoricalImputeStrategy = "missing"
    outlier_strategy: OutlierStrategy = "none"
    rare_category_min_freq: float = Field(default=0.02, ge=0.0, le=0.2)
    extract_date_parts: bool = True
    repair_numeric_text: bool = True
    reason: str = "Default rule-based cleaning strategy."


class CVResult(BaseModel):
    model_name: str
    cv_score: float
    cv_std: float
    train_score: float
    metric_name: str
    higher_is_better: bool
    is_baseline: bool = False
    is_tuned: bool = False
    params: dict[str, Any] = Field(default_factory=dict)
    fit_seconds: float = 0.0


class AuditFinding(BaseModel):
    column: str | None = None
    check: str
    severity: AuditSeverity
    evidence: str
    action: AuditAction
    action_label: str
    override_hint: str
    blocked: bool = False
    score: float | None = None


class UserOverrides(BaseModel):
    keep_columns: list[str] = Field(default_factory=list)
    drop_columns: list[str] = Field(default_factory=list)
    force_time_split: bool | None = None
    time_column: str | None = None


class FramerDecision(BaseModel):
    target: str | None = None
    task: TaskType | None = None
    time_column: str | None = None
    reason: str = ""


class AnalystDecision(BaseModel):
    insights: list[str] = Field(default_factory=list, max_length=5)
    reason: str = ""

    @field_validator("insights")
    @classmethod
    def cap_insights(cls, v: list[str]) -> list[str]:
        cleaned = [item.strip() for item in v if item and item.strip()]
        return cleaned[:5]


class CleanerDecision(BaseModel):
    numeric_impute: NumericImputeStrategy = "median"
    categorical_impute: CategoricalImputeStrategy = "missing"
    outlier_strategy: OutlierStrategy = "none"
    rare_category_min_freq: float = Field(default=0.02, ge=0.0, le=0.2)
    extract_date_parts: bool = True
    repair_numeric_text: bool = True
    reason: str = ""


class FeatureDecision(BaseModel):
    exclude_columns: list[str] = Field(default_factory=list)
    reasons: dict[str, str] = Field(default_factory=dict)
    reason: str = ""


class ModellerDecision(BaseModel):
    models: list[str] = Field(default_factory=list)
    reason: str = ""


class ReporterDecision(BaseModel):
    summary: str = ""
    recommendations: list[str] = Field(default_factory=list, max_length=5)
    reason: str = ""


class RunState(BaseModel):
    """Shared state passed across all seven agents."""

    # Required core state fields (Section 4)
    problem: str = ""
    target: str | None = None
    task: TaskType | None = None
    classes: list[str] = Field(default_factory=list)
    time_column: str | None = None
    profile: dict[str, Any] = Field(default_factory=dict)
    duplicates: int = 0
    insights: list[str] = Field(default_factory=list)
    cleaning_plan: CleaningPlan = Field(default_factory=CleaningPlan)
    features: list[str] = Field(default_factory=list)
    dropped: dict[str, str] = Field(default_factory=dict)
    blocked: list[str] = Field(default_factory=list)
    cv_results: list[CVResult] = Field(default_factory=list)
    best_model: str | None = None
    test_score: float | None = None
    baseline_score: float | None = None
    warnings: list[str] = Field(default_factory=list)
    summary: str = ""
    decision_log: list[DecisionEntry] = Field(default_factory=list)

    # Supporting run metadata
    metric_name: str = ""
    metric_higher_is_better: bool = True
    baseline_test_score: float | None = None
    split_strategy: SplitStrategy = "random"
    test_size: float = 0.2
    random_state: int = 42
    train_rows: int = 0
    test_rows: int = 0
    original_rows: int = 0
    sampled_rows: int = 0
    dropped_missing_target: int = 0
    audit_findings: list[AuditFinding] = Field(default_factory=list)
    overrides: UserOverrides = Field(default_factory=UserOverrides)
    retry_count: int = 0
    used_llm: dict[str, bool] = Field(default_factory=dict)
    best_model_params: dict[str, Any] = Field(default_factory=dict)
    model_card: dict[str, Any] = Field(default_factory=dict)
    recommendations: list[str] = Field(default_factory=list)
    dataset_name: str = ""
    numeric_text_columns: list[str] = Field(default_factory=list)
    date_columns: list[str] = Field(default_factory=list)
    multilabel_columns: list[str] = Field(default_factory=list)
    geo_columns: list[str] = Field(default_factory=list)
    post_outcome_warnings: list[str] = Field(default_factory=list)
    currency_warnings: list[str] = Field(default_factory=list)
    insight_cards: list[dict[str, str]] = Field(default_factory=list)
    feature_importances: list[dict[str, Any]] = Field(default_factory=list)
    feature_importance_method: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)

    def log(self, agent: str, decision: str, reason: str) -> None:
        self.decision_log.append(
            DecisionEntry(agent=agent, decision=decision, reason=reason)
        )
