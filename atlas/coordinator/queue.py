"""DB-backed task queue with leases.

Lease, start, heartbeat, success, failure and recovery are all compare-and-set updates. A worker whose
lease was lost (expired and re-leased, or the run was canceled) cannot commit: its CAS fails and the
whole result transaction rolls back, so a logical result is committed at most once.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from atlas.contracts import EventKind, RunState, TaskKind, TaskState
from atlas.metadata import Database, dumps

from .events import emit
from .statemachine import (
    TASK_TRANSITIONS,
    TERMINAL_RUN_STATES,
    TERMINAL_TASK_STATES,
    StaleState,
    cas_run,
    cas_task,
)

SCHEDULABLE_RUN_STATES = {RunState.RUNNING, RunState.EVALUATING, RunState.FINAL_TEST}


class LeaseLost(RuntimeError):
    pass


def _project_of(conn: sqlite3.Connection, run_id: str) -> str:
    return conn.execute("SELECT project_id FROM runs WHERE id = ?", (run_id,)).fetchone()[0]


def _task_event(
    conn,
    task: sqlite3.Row | dict,
    kind: EventKind,
    worker: str | None = None,
    error: str | None = None,
    attempt=None,
):
    emit(
        conn,
        project_id=_project_of(conn, task["run_id"]),
        run_id=task["run_id"],
        kind=kind,
        source="coordinator",
        correlation_id=task["id"],
        payload={
            "task_id": task["id"],
            "kind": task["kind"],
            "attempt": task["attempt"] if attempt is None else attempt,
            "worker_id": worker,
            "error": error,
        },
    )


def set_run_state(conn: sqlite3.Connection, run_id: str, new: RunState, outcome: str | None = None) -> None:
    cur = RunState(conn.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone()[0])
    if cur == new:
        return
    fields = {"outcome": outcome} if outcome is not None else {}
    cas_run(conn, run_id, cur, new, **fields)
    emit(
        conn,
        project_id=_project_of(conn, run_id),
        run_id=run_id,
        kind=EventKind.RUN_STATE_CHANGED,
        source="coordinator",
        payload={"from_state": cur.value, "to_state": new.value},
    )
    if new == RunState.COMPLETED:
        emit(
            conn,
            project_id=_project_of(conn, run_id),
            run_id=run_id,
            kind=EventKind.RUN_COMPLETED,
            source="coordinator",
            payload={"outcome": outcome or ""},
        )


def advance_run(conn: sqlite3.Connection, run_id: str) -> None:
    """Propagate terminal task outcomes: skip tasks whose required dependency did not succeed,
    and move the run when its stage is finished."""
    run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    state = RunState(run["state"])
    if state in TERMINAL_RUN_STATES:
        return
    plan = conn.execute("SELECT config_json FROM plans WHERE id = ?", (run["plan_id"],)).fetchone()
    purpose = json.loads(plan["config_json"]).get("purpose", "experiment") if plan else "experiment"
    tasks = {r["name"]: r for r in conn.execute("SELECT * FROM tasks WHERE run_id = ?", (run_id,))}

    changed = True
    while changed:
        changed = False
        for t in tasks.values():
            if TaskState(t["state"]) != TaskState.QUEUED:
                continue
            for d in json.loads(t["deps_json"]):
                dep = tasks.get(d["task"])
                if dep is None:
                    continue
                ds = TaskState(dep["state"])
                if d["require"] == "succeeded" and ds in TERMINAL_TASK_STATES and ds != TaskState.SUCCEEDED:
                    cas_task(
                        conn,
                        t["id"],
                        TaskState.QUEUED,
                        TaskState.SKIPPED,
                        error=f"dependency {dep['name']} {ds}",
                    )
                    _task_event(
                        conn, t, EventKind.TASK_CANCELED, error=f"skipped: dependency {dep['name']} {ds}"
                    )
                    changed = True
                    break
        if changed:
            tasks = {r["name"]: r for r in conn.execute("SELECT * FROM tasks WHERE run_id = ?", (run_id,))}

    states = {n: TaskState(t["state"]) for n, t in tasks.items()}
    split_state = states.get("split")
    if split_state in {TaskState.FAILED, TaskState.SKIPPED, TaskState.CANCELED}:
        set_run_state(conn, run_id, RunState.FAILED, outcome="split_failed")
        return

    if purpose == "reproduction":
        if all(s in TERMINAL_TASK_STATES for s in states.values()):
            ok = all(s == TaskState.SUCCEEDED for s in states.values())
            if state == RunState.RUNNING:
                set_run_state(conn, run_id, RunState.EVALUATING)
            set_run_state(
                conn,
                run_id,
                RunState.COMPLETED if ok else RunState.FAILED,
                outcome="reproduced" if ok else "reproduction_failed",
            )
        return

    ev = states.get("evaluate")
    if ev == TaskState.FAILED or ev == TaskState.SKIPPED:
        set_run_state(conn, run_id, RunState.FAILED, outcome="evaluation_failed")
        return
    ft = [t for t in tasks.values() if t["kind"] == TaskKind.FINAL_TEST]
    if ft:
        fs = TaskState(ft[0]["state"])
        if fs == TaskState.SUCCEEDED:
            set_run_state(conn, run_id, RunState.COMPLETED, outcome="final_evaluation_recorded")
        elif fs in TERMINAL_TASK_STATES:
            set_run_state(conn, run_id, RunState.FAILED, outcome="final_evaluation_failed")


class TaskQueue:
    def __init__(self, db: Database, lease_seconds: float):
        self.db = db
        self.lease_seconds = lease_seconds

    # ---------------------------------------------------------------- leasing

    def lease(self, worker_id: str, run_id: str | None = None) -> dict[str, Any] | None:
        now = time.time()
        with self.db.tx() as conn:
            sql = """SELECT t.*, r.state AS run_state, r.started_at AS run_started, r.budget_json
                     FROM tasks t JOIN runs r ON r.id = t.run_id
                     WHERE t.state = 'queued'"""
            params: tuple = ()
            if run_id:
                sql += " AND t.run_id = ?"
                params = (run_id,)
            sql += " ORDER BY t.created_at, t.name"
            for t in conn.execute(sql, params).fetchall():
                if RunState(t["run_state"]) not in SCHEDULABLE_RUN_STATES:
                    continue
                if self._budget_exhausted(conn, t, now):
                    continue
                deps = json.loads(t["deps_json"])
                dep_rows = {
                    r["name"]: TaskState(r["state"])
                    for r in conn.execute("SELECT name, state FROM tasks WHERE run_id = ?", (t["run_id"],))
                }
                ready = all(
                    (dep_rows.get(d["task"]) == TaskState.SUCCEEDED)
                    if d["require"] == "succeeded"
                    else (dep_rows.get(d["task"]) in TERMINAL_TASK_STATES)
                    for d in deps
                )
                if not ready:
                    continue
                cas_task(
                    conn,
                    t["id"],
                    TaskState.QUEUED,
                    TaskState.LEASED,
                    lease_owner=worker_id,
                    lease_until=now + self.lease_seconds,
                    heartbeat_at=now,
                    attempt=t["attempt"] + 1,
                )
                _task_event(conn, t, EventKind.TASK_LEASED, worker=worker_id, attempt=t["attempt"] + 1)
                row = conn.execute("SELECT * FROM tasks WHERE id = ?", (t["id"],)).fetchone()
                return dict(row)
        return None

    def _budget_exhausted(self, conn: sqlite3.Connection, t: sqlite3.Row, now: float) -> bool:
        """Wall-clock budget: once spent, queued trials are canceled (evaluation of finished work still runs)."""
        if not t["run_started"] or t["kind"] != TaskKind.TRIAL:
            return False
        budget = json.loads(t["budget_json"])
        started = datetime.fromisoformat(t["run_started"]).timestamp()
        if now - started <= budget["max_run_seconds"]:
            return False
        cas_task(conn, t["id"], TaskState.QUEUED, TaskState.CANCELED, error="run wall-clock budget exhausted")
        _task_event(conn, t, EventKind.TASK_CANCELED, error="run wall-clock budget exhausted")
        advance_run(conn, t["run_id"])
        return True

    def start(self, task: dict[str, Any], worker_id: str) -> None:
        with self.db.tx() as conn:
            cas_task(conn, task["id"], TaskState.LEASED, TaskState.RUNNING, owner=worker_id)
            _task_event(conn, task, EventKind.TASK_STARTED, worker=worker_id)
            if task["kind"] == TaskKind.EVALUATE:
                set_run_state(conn, task["run_id"], RunState.EVALUATING)

    def heartbeat(self, task_id: str, worker_id: str) -> bool:
        now = time.time()
        with self.db.tx() as conn:
            cur = conn.execute(
                """UPDATE tasks SET lease_until = ?, heartbeat_at = ?
                   WHERE id = ? AND lease_owner = ? AND state IN ('leased', 'running')""",
                (now + self.lease_seconds, now, task_id, worker_id),
            )
            return cur.rowcount == 1

    # ----------------------------------------------------------------- results

    def commit_success(
        self,
        task: dict[str, Any],
        worker_id: str,
        write: Callable[[sqlite3.Connection], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run ``write`` (artifact rows, trial rows, metrics, events) and mark the task succeeded,
        all in one transaction. If the lease was lost, nothing is committed."""
        with self.db.tx() as conn:
            try:
                cas_task(conn, task["id"], TaskState.RUNNING, TaskState.SUCCEEDED, owner=worker_id)
            except StaleState as exc:
                raise LeaseLost(str(exc)) from exc
            result = write(conn)
            conn.execute("UPDATE tasks SET result_json = ? WHERE id = ?", (dumps(result), task["id"]))
            _task_event(conn, task, EventKind.TASK_SUCCEEDED, worker=worker_id)
            advance_run(conn, task["run_id"])
            return result

    def fail(self, task: dict[str, Any], worker_id: str, error: str, retryable: bool) -> TaskState:
        with self.db.tx() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task["id"],)).fetchone()
            current = TaskState(row["state"])
            if current not in (TaskState.LEASED, TaskState.RUNNING) or row["lease_owner"] != worker_id:
                return current  # lease already lost; someone else owns the outcome
            if retryable and row["attempt"] < row["max_attempts"]:
                new = TaskState.QUEUED
                cas_task(
                    conn,
                    task["id"],
                    current,
                    new,
                    owner=worker_id,
                    lease_owner=None,
                    lease_until=None,
                    error=error,
                )
            else:
                new = TaskState.FAILED
                cas_task(conn, task["id"], current, new, owner=worker_id, error=error)
            _task_event(conn, row, EventKind.TASK_FAILED, worker=worker_id, error=error)
            advance_run(conn, task["run_id"])
            return new

    def recover_expired(self, now: float | None = None) -> list[str]:
        """Reclaim tasks whose worker stopped heartbeating. A task that already committed is
        succeeded (commit is atomic), so an expired lease always means the work did not commit."""
        now = time.time() if now is None else now
        recovered: list[str] = []
        with self.db.tx() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE state IN ('leased', 'running') AND lease_until < ?", (now,)
            ).fetchall()
            for t in rows:
                state = TaskState(t["state"])
                if t["attempt"] < t["max_attempts"]:
                    cas_task(
                        conn,
                        t["id"],
                        state,
                        TaskState.QUEUED,
                        lease_owner=None,
                        lease_until=None,
                        error="worker lease expired",
                    )
                else:
                    cas_task(
                        conn,
                        t["id"],
                        state,
                        TaskState.FAILED,
                        error="worker lease expired; attempts exhausted",
                    )
                _task_event(conn, t, EventKind.TASK_RECOVERED, error="worker lease expired")
                advance_run(conn, t["run_id"])
                recovered.append(t["id"])
        return recovered

    def cancel_run(self, run_id: str) -> bool:
        """Idempotent. Stops scheduling, cancels non-terminal tasks; running workers lose their CAS."""
        with self.db.tx() as conn:
            run = conn.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run is None:
                raise KeyError(run_id)
            if RunState(run["state"]) in TERMINAL_RUN_STATES:
                return False
            for t in conn.execute("SELECT * FROM tasks WHERE run_id = ?", (run_id,)).fetchall():
                st = TaskState(t["state"])
                if TaskState.CANCELED in TASK_TRANSITIONS[st]:
                    cas_task(conn, t["id"], st, TaskState.CANCELED, error="run canceled")
                    _task_event(conn, t, EventKind.TASK_CANCELED, error="run canceled")
            set_run_state(conn, run_id, RunState.CANCELED, outcome="canceled_by_user")
            return True
