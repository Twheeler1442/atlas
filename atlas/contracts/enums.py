"""Status enums. Values are persisted, so renaming one is a migration."""

from __future__ import annotations

from enum import StrEnum


class RunState(StrEnum):
    DRAFT = "draft"
    INVESTIGATING = "investigating"
    REVIEW = "review"
    RUNNING = "running"
    EVALUATING = "evaluating"
    FINAL_TEST = "final_test"
    REGISTRY = "registry"
    LOCAL_DEPLOYMENT = "local_deployment"
    MONITORING = "monitoring"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    CANCELED = "canceled"
    FAILED = "failed"


class TaskState(StrEnum):
    DRAFT = "draft"
    QUEUED = "queued"
    LEASED = "leased"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    BLOCKED = "blocked"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PRUNED = "pruned"
    CANCELED = "canceled"
    SKIPPED = "skipped"
    SUPERSEDED = "superseded"


class TaskKind(StrEnum):
    SPLIT = "split"
    TRIAL = "trial"
    EVALUATE = "evaluate"
    FINAL_TEST = "final_test"


class Severity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


BLOCKING_SEVERITIES = frozenset({Severity.HIGH, Severity.CRITICAL})


class FindingStatus(StrEnum):
    OPEN = "open"
    ACCEPTED = "accepted"  # recommended action applied
    JUSTIFIED = "justified"  # user keeps the feature and records provenance
    DISMISSED = "dismissed"  # user judges the finding not applicable, with a reason


class ActionKind(StrEnum):
    EXCLUDE_FEATURE = "exclude_feature"
    DEDUPLICATE_ROWS = "deduplicate_rows"
    CHANGE_SPLIT_STRATEGY = "change_split_strategy"
    REVIEW = "review"
    NO_ACTION = "no_action"


class AutonomyMode(StrEnum):
    OBSERVER = "observer"
    COPILOT = "copilot"
    MISSION = "mission"
    RESEARCH_SANDBOX = "research_sandbox"


class SplitStrategy(StrEnum):
    TEMPORAL = "temporal"
    GROUP = "group"
    STRATIFIED_RANDOM = "stratified_random"


class SplitRole(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class MetricScope(StrEnum):
    CV_FOLD = "cv_fold"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class Sensitivity(StrEnum):
    LOCAL_ONLY = "local_only"  # raw records; never leaves the machine
    INTERNAL = "internal"  # derived artifacts that may contain row-level values
    AGGREGATE = "aggregate"  # summaries with no row-level values


class LogicalType(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"
    TEXT = "text"
    CONSTANT = "constant"
