"""Typed contracts. ``extra="forbid"`` everywhere: an unknown key is a bug or an attack, never ignored."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .enums import (
    ActionKind,
    AutonomyMode,
    FindingStatus,
    MetricScope,
    Severity,
    SplitStrategy,
)

SUPPORTED_ADAPTERS = ("prior_baseline", "logistic", "random_forest", "gradient_boosting")
SUPPORTED_METRICS = ("average_precision", "roc_auc", "log_loss", "brier")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- findings


class ProposedAction(Strict):
    kind: ActionKind
    column: str | None = None

    @model_validator(mode="after")
    def _column_required(self) -> ProposedAction:
        if self.kind == ActionKind.EXCLUDE_FEATURE and not self.column:
            raise ValueError("exclude_feature requires a column")
        return self


class Finding(Strict):
    finding_id: str
    dataset_version_id: str
    mission_version_id: str | None = None
    agent_role: Literal["data_investigator", "leakage_auditor"]
    check: str
    severity: Severity
    summary: str
    evidence: dict[str, Any]
    affected_columns: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    proposed_action: ProposedAction
    scope: str  # which rows the evidence was computed on, e.g. "full" or "pre_holdout"
    status: FindingStatus = FindingStatus.OPEN


class Disposition(Strict):
    status: Literal[FindingStatus.ACCEPTED, FindingStatus.JUSTIFIED, FindingStatus.DISMISSED]
    actor: str = Field(min_length=1)
    rationale: str = Field(min_length=3)


# ---------------------------------------------------------------- mission


class ValidationSpec(Strict):
    strategy: SplitStrategy
    holdout: Literal["locked"] = "locked"
    holdout_fraction: float = Field(default=0.2, gt=0.0, lt=0.6)
    validation_fraction: float = Field(default=0.2, gt=0.0, lt=0.6)
    n_folds: int = Field(default=3, ge=2, le=10)
    seed: int = 42
    group_key: str | None = None

    @model_validator(mode="after")
    def _fractions(self) -> ValidationSpec:
        if self.holdout_fraction + self.validation_fraction >= 0.8:
            raise ValueError("holdout + validation fractions leave too little training data")
        if self.strategy == SplitStrategy.GROUP and not self.group_key:
            raise ValueError("group strategy requires group_key")
        return self


class MetricSpec(Strict):
    name: Literal["average_precision", "roc_auc", "log_loss", "brier"]
    direction: Literal["maximize", "minimize"]
    min_improvement: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _direction_matches(self) -> MetricSpec:
        expected = "minimize" if self.name in {"log_loss", "brier"} else "maximize"
        if self.direction != expected:
            raise ValueError(f"{self.name} must be {expected}d")
        return self


class Budget(Strict):
    max_trials: int = Field(default=20, ge=1, le=1000)
    max_workers: int = Field(default=1, ge=1, le=64)
    max_run_seconds: int = Field(default=1800, ge=1)
    max_task_attempts: int = Field(default=3, ge=1, le=10)
    trial_timeout_seconds: int = Field(default=300, ge=1)


class DataPolicy(Strict):
    raw_external_transfer: Literal[False] = False


class DeploymentPolicy(Strict):
    requires_user_approval: Literal[True] = True


class MissionContract(Strict):
    mission_id: str = Field(pattern=r"^[a-z0-9_\-]{1,64}$")
    version: int = Field(ge=1)
    dataset_version_id: str
    objective: str = Field(min_length=5)
    purpose: str = ""
    task_type: Literal["binary_classification"]
    target: str
    positive_label: int | str = 1
    entity_key: str
    prediction_timestamp: str
    horizon_days: int = Field(ge=1, le=3650)
    excluded_features: list[str] = Field(default_factory=list)
    engineer_date_features: bool = False
    validation: ValidationSpec
    metric: MetricSpec
    model_families: list[Literal["prior_baseline", "logistic", "random_forest", "gradient_boosting"]]
    search: dict[str, dict[str, list[float | int | str | None]]] = Field(default_factory=dict)
    budget: Budget = Field(default_factory=Budget)
    data_policy: DataPolicy = Field(default_factory=DataPolicy)
    deployment: DeploymentPolicy = Field(default_factory=DeploymentPolicy)
    autonomy_mode: AutonomyMode = AutonomyMode.COPILOT

    @field_validator("model_families")
    @classmethod
    def _baseline_first(cls, v: list[str]) -> list[str]:
        if "prior_baseline" not in v:
            raise ValueError("every mission needs a baseline: include prior_baseline")
        if len(set(v)) != len(v):
            raise ValueError("duplicate model family")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> MissionContract:
        if self.target in self.excluded_features:
            raise ValueError("target cannot be listed as an excluded feature")
        for fam in self.search:
            if fam not in self.model_families:
                raise ValueError(f"search space given for {fam!r}, which is not an allowed model family")
        return self

    def with_changes(self, **changes: Any) -> MissionContract:
        """New version; the old contract object is never mutated."""
        data = self.model_dump()
        data.update(changes)
        data["version"] = self.version + 1
        return MissionContract.model_validate(data)


# ---------------------------------------------------------------- experiments


class TrialSpec(Strict):
    adapter: Literal["prior_baseline", "logistic", "random_forest", "gradient_boosting"]
    params: dict[str, float | int | str | None] = Field(default_factory=dict)
    seed: int


class MetricRecord(Strict):
    name: str
    definition: str
    value: float | None  # None means undefined for this scope, never silently 0
    scope: MetricScope
    fold: int | None = None
    sample_count: int
    positive_count: int
    ci_low: float | None = None
    ci_high: float | None = None
    ci_method: str | None = None
    note: str | None = None
