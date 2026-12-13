"""Event catalog (spec 15.2). Every payload kind has its own schema; unknown kinds are refused."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel

from .models import Strict


class EventKind(StrEnum):
    DATASET_INGESTED = "dataset.ingested"
    DATASET_PROFILED = "dataset.profiled"
    FINDING_CREATED = "finding.created"
    FINDING_DISPOSITIONED = "finding.dispositioned"
    MISSION_VERSIONED = "mission.versioned"
    PLAN_PROPOSED = "plan.proposed"
    PLAN_APPROVED = "plan.approved"
    PLAN_REJECTED = "plan.rejected"
    RUN_STATE_CHANGED = "run.state_changed"
    RUN_BLOCKED = "run.blocked"
    RUN_COMPLETED = "run.completed"
    TASK_QUEUED = "task.queued"
    TASK_LEASED = "task.leased"
    TASK_STARTED = "task.started"
    TASK_SUCCEEDED = "task.succeeded"
    TASK_FAILED = "task.failed"
    TASK_CANCELED = "task.canceled"
    TASK_RECOVERED = "task.recovered"
    TRIAL_COMPLETED = "trial.completed"
    EVALUATION_COMPLETED = "evaluation.completed"
    SELECTION_LOCKED = "selection.locked"
    FINALTEST_COMPLETED = "finaltest.completed"
    ACCESS_DENIED = "access.denied"
    REPRODUCTION_COMPLETED = "reproduction.completed"


class DatasetIngested(Strict):
    dataset_version_id: str
    content_hash: str
    rows: int
    columns: int
    duplicate_of: str | None = None


class DatasetProfiled(Strict):
    dataset_version_id: str
    profile_artifact_id: str
    finding_count: int


class FindingCreated(Strict):
    finding_id: str
    check: str
    severity: str


class FindingDispositioned(Strict):
    finding_id: str
    status: str
    actor: str


class MissionVersioned(Strict):
    mission_id: str
    version: int
    mission_version_id: str


class PlanProposed(Strict):
    plan_id: str
    task_count: int
    trial_count: int


class PlanDecision(Strict):
    plan_id: str
    reasons: list[str] = []


class RunStateChanged(Strict):
    from_state: str
    to_state: str


class RunBlocked(Strict):
    reasons: list[str]


class RunCompleted(Strict):
    outcome: str


class TaskEvent(Strict):
    task_id: str
    kind: str
    attempt: int
    worker_id: str | None = None
    error: str | None = None


class TrialCompleted(Strict):
    trial_id: str
    adapter: str
    status: str
    metric_ids: list[str]
    artifact_ids: list[str]


class EvaluationCompleted(Strict):
    evaluation_artifact_id: str
    recommended_trial_id: str | None
    eligible_count: int


class SelectionLocked(Strict):
    lock_id: str
    trial_id: str
    protocol_hash: str


class FinalTestCompleted(Strict):
    lock_id: str
    trial_id: str
    metric_ids: list[str]


class AccessDenied(Strict):
    resource: str
    reason: str
    actor: str


class ReproductionCompleted(Strict):
    source_trial_id: str
    new_trial_id: str
    matched: bool


PAYLOAD_SCHEMAS: dict[EventKind, type[BaseModel]] = {
    EventKind.DATASET_INGESTED: DatasetIngested,
    EventKind.DATASET_PROFILED: DatasetProfiled,
    EventKind.FINDING_CREATED: FindingCreated,
    EventKind.FINDING_DISPOSITIONED: FindingDispositioned,
    EventKind.MISSION_VERSIONED: MissionVersioned,
    EventKind.PLAN_PROPOSED: PlanProposed,
    EventKind.PLAN_APPROVED: PlanDecision,
    EventKind.PLAN_REJECTED: PlanDecision,
    EventKind.RUN_STATE_CHANGED: RunStateChanged,
    EventKind.RUN_BLOCKED: RunBlocked,
    EventKind.RUN_COMPLETED: RunCompleted,
    EventKind.TASK_QUEUED: TaskEvent,
    EventKind.TASK_LEASED: TaskEvent,
    EventKind.TASK_STARTED: TaskEvent,
    EventKind.TASK_SUCCEEDED: TaskEvent,
    EventKind.TASK_FAILED: TaskEvent,
    EventKind.TASK_CANCELED: TaskEvent,
    EventKind.TASK_RECOVERED: TaskEvent,
    EventKind.TRIAL_COMPLETED: TrialCompleted,
    EventKind.EVALUATION_COMPLETED: EvaluationCompleted,
    EventKind.SELECTION_LOCKED: SelectionLocked,
    EventKind.FINALTEST_COMPLETED: FinalTestCompleted,
    EventKind.ACCESS_DENIED: AccessDenied,
    EventKind.REPRODUCTION_COMPLETED: ReproductionCompleted,
}


def validate_payload(kind: str, payload: dict) -> dict:
    try:
        ek = EventKind(kind)
    except ValueError as exc:
        raise ValueError(f"unknown event kind {kind!r}") from exc
    return PAYLOAD_SCHEMAS[ek].model_validate(payload).model_dump(mode="json")
