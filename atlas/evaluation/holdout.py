"""Protected holdout. Opening it requires a selection lock on the run, a final-test task, and that the
lock has not been evaluated before. Every refusal is recorded as a denied decision plus an event."""

from __future__ import annotations

from typing import Any

from atlas.contracts import EventKind, TaskKind
from atlas.coordinator.events import emit
from atlas.evidence import ArtifactStore
from atlas.metadata import Database, dumps, new_id, utcnow


class HoldoutAccessDenied(PermissionError):
    pass


def _deny(db: Database, *, project_id: str, run_id: str, actor: str, reason: str) -> None:
    with db.tx() as conn:
        conn.execute(
            """INSERT INTO decisions(id, project_id, run_id, actor, action, scope_json, evidence_ids_json,
                                     policy_outcome, rationale, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                new_id("dec"),
                project_id,
                run_id,
                actor,
                "open_holdout",
                dumps({"run_id": run_id}),
                "[]",
                "denied",
                reason,
                utcnow(),
            ),
        )
        emit(
            conn,
            project_id=project_id,
            run_id=run_id,
            kind=EventKind.ACCESS_DENIED,
            source="policy",
            payload={"resource": f"holdout:{run_id}", "reason": reason, "actor": actor},
        )


def open_holdout(
    db: Database, store: ArtifactStore, *, run_id: str, requester_kind: str, actor: str
) -> dict[str, Any]:
    run = db.one("SELECT project_id FROM runs WHERE id = ?", (run_id,))
    if run is None:
        raise KeyError(run_id)
    project_id = run["project_id"]
    lock = db.one("SELECT * FROM selection_locks WHERE run_id = ?", (run_id,))
    reason = None
    if requester_kind != TaskKind.FINAL_TEST:
        reason = f"{requester_kind} tasks may not read the protected holdout"
    elif lock is None:
        reason = "no selection lock: the candidate and protocol must be frozen first"
    elif lock["final_evaluated_at"] is not None:
        reason = (
            "this selection lock was already evaluated on the holdout; a second look would bias the estimate"
        )
    if reason:
        _deny(db, project_id=project_id, run_id=run_id, actor=actor, reason=reason)
        raise HoldoutAccessDenied(reason)
    split = db.one(
        """SELECT s.holdout_artifact_id FROM splits s JOIN trials t ON t.split_id = s.id WHERE t.id = ?""",
        (lock["trial_id"],),
    )
    return store.get_json(split["holdout_artifact_id"])
